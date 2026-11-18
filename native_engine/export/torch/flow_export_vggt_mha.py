"""Replace VGGT's global attention with ORT's memory-efficient fused op.

The exported graph materialises an L x L score matrix per inter-frame block, so a
77-view clip asks for 111.7 GiB. ORT's com.microsoft.MultiHeadAttention is
measured memory-linear (73,728 tokens still runs), so each quadratic site is
rewritten to it. The graph already pre-scales q and k by sqrt(1/sqrt(head_dim)),
hence `scale=1.0` keeps the maths identical.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FLOW = ROOT / "native_engine" / "onnx" / "flow"
SOURCE = FLOW / "vggt_pose_enc.onnx"
TARGET = FLOW / "vggt_pose_enc_mha.onnx"
HEADS = 16
HEAD_DIM = 64
SITE = "/inter_frame_blocks."


def main() -> int:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    print("loading", SOURCE.name, flush=True)
    model = onnx.load(str(SOURCE))
    graph = model.graph
    consumers = {}
    for node in graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)

    rewritten = []
    remove = set()
    rewire = {}
    constants = {}
    for node in graph.node:
        if node.op_type != "MatMul" or not node.name.endswith("/attn/MatMul"):
            continue
        if SITE not in node.name:
            continue
        soft = next((c for c in consumers.get(node.output[0], [])
                     if c.op_type == "Softmax"), None)
        merged = next((c for c in consumers.get(soft.output[0], [])
                       if c.op_type == "MatMul"), None) if soft is not None else None
        if merged is None:
            print("skip:", node.name, flush=True)
            continue
        q, k, v = node.input[0], node.input[1], merged.input[1]
        prefix = node.name.rsplit("/attn/", 1)[0] + "/attn/mha"
        merged3 = prefix + "/merged"
        out = prefix + "/out"
        constants[prefix + "/hidden"] = [0, 0, HEADS * HEAD_DIM]
        constants[prefix + "/split"] = [0, 0, HEADS, HEAD_DIM]
        # q and v are (B,H,L,D); k already arrives as the transposed (B,H,D,L).
        for label, source, perm in (("q", q, [0, 2, 1, 3]), ("k", k, [0, 3, 1, 2]),
                                    ("v", v, [0, 2, 1, 3])):
            staged = prefix + "/" + label + "__t"
            rewritten.append(helper.make_node("Transpose", [source], [staged],
                                              name=staged + "/Transpose", perm=perm))
            rewritten.append(helper.make_node("Reshape", [staged, prefix + "/hidden"],
                                              [prefix + "/" + label],
                                              name=prefix + "/" + label + "/Reshape"))
        rewritten.append(helper.make_node(
            "MultiHeadAttention", [prefix + "/q", prefix + "/k", prefix + "/v"], [merged3],
            name=prefix + "/MHA", domain="com.microsoft", num_heads=HEADS, scale=1.0))
        rewritten.append(helper.make_node("Reshape", [merged3, prefix + "/split"],
                                          [merged3 + "__4d"], name=prefix + "/ReshapeOut"))
        rewritten.append(helper.make_node("Transpose", [merged3 + "__4d"], [out],
                                          name=prefix + "/TransposeOut", perm=[0, 2, 1, 3]))
        remove.update({node.name, soft.name, merged.name})
        rewire[merged.output[0]] = out

    if not rewire:
        raise SystemExit("no attention sites matched")

    for name, value in constants.items():
        graph.initializer.append(
            numpy_helper.from_array(np.array(value, dtype=np.int64), name))

    kept = [n for n in graph.node if n.name not in remove]
    for node in kept:
        for index, value in enumerate(node.input):
            if value in rewire:
                node.input[index] = rewire[value]
    for value in graph.output:
        if value.name in rewire:
            value.name = rewire[value.name]
    del graph.node[:]
    graph.node.extend(kept + rewritten)

    model.opset_import.extend([helper.make_opsetid("com.microsoft", 1)])
    data = FLOW / "vggt_pose_enc_mha.data"
    data.unlink(missing_ok=True)
    for item in graph.initializer:
        item.ClearField("external_data")
        item.data_location = 0
    onnx.save_model(model, str(TARGET), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=data.name, size_threshold=1024)
    print("%s sites=%d nodes=%d graph=%.1f MB data=%.2f GB" % (
        TARGET.name, len(rewire), len(graph.node), TARGET.stat().st_size / 1e6,
        data.stat().st_size / 1e9), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
