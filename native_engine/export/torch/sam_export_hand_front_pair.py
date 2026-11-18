"""Re-export only hand_head_front at the fixed batch of two hands.

The driver runs both hands through the head in one pass, so the graph must accept
two tokens. The hand-branch export script ships it at batch one; this rewrites it
and reports any dangling empty inputs the export introduces.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
OUT = ROOT / "native_engine" / "onnx" / "sam"


def repair_shape_only_inputs(graph) -> list[str]:
    """Fill in empty inputs whose only consumer is a Shape op.

    torch's tracer drops the tensor of an in-place index assignment and leaves a
    dangling input. When nothing but a Shape reads the result, the values are
    irrelevant, so a zero block of the same shape is an exact stand-in.
    """
    import numpy as np
    from onnx import numpy_helper

    consumers = {}
    for node in graph.node:
        for value in node.output:
            consumers.setdefault(value, []).append(node)
    constants = {}
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
    repaired = []
    for node in graph.node:
        if not any(value == "" for value in node.input):
            continue
        if not all(consumer.op_type == "Shape"
                   for value in node.output for consumer in consumers.get(value, [])):
            # Clip and friends declare optional inputs; an empty name there is legal.
            continue
        known = [constants.get(value) for value in node.input if value]
        reference = next((value for value in known if value is not None), None)
        if reference is None:
            raise RuntimeError("cannot size the repair for " + node.name)
        name = "__repaired_" + node.name.strip("/").replace("/", "_")
        block = numpy_helper.from_array(np.zeros(reference.shape, dtype=reference.dtype), name)
        graph.initializer.append(block)
        for index, value in enumerate(node.input):
            if value == "":
                node.input[index] = name
        repaired.append(node.name)
    return repaired


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import types

    import onnx
    import torch

    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
    from mocap.flow_sam import build_extractor
    import mhr_head_torch

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model
    # The mutation-free core must be installed before tracing, otherwise the
    # in-place index assignments leave dangling inputs in the exported graph.
    mhr_head_torch.install(model)
    head = model.head_pose_hand
    head._front = types.MethodType(mhr_head_torch.make_front(), head)

    class Front(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def forward(self, token_in, init):
            return self.owner._front(token_in, init)

    generator = torch.Generator().manual_seed(0)
    batch = 1 if "--batch" not in sys.argv else int(sys.argv[sys.argv.index("--batch") + 1])
    pose = torch.randn(batch, 1024, generator=generator)
    init = model.init_pose_hand.weight.detach().expand(batch, -1).contiguous()
    with torch.no_grad():
        expected = Front(head).eval()(pose, init)

    target = OUT / "hand_head_front.onnx"
    torch.onnx.export(Front(head).eval(), (pose, init), str(target), opset_version=17,
                      input_names=["token", "init"],
                      output_names=["identity", "model_params", "expr"],
                      do_constant_folding=True, dynamo=False, dynamic_axes=None)
    model_graph = onnx.load(str(target), load_external_data=False)
    graph = model_graph.graph
    repaired = repair_shape_only_inputs(graph)
    if repaired:
        onnx.save(model_graph, str(target))
        print("repaired dangling inputs:", repaired, flush=True)
    empty = [n.name for n in graph.node if any(x == "" for x in n.input)]
    print("%s nodes=%d empty=%d %s" % (target.name, len(graph.node), len(empty), empty[:5]),
          flush=True)
    for value in graph.input:
        print("input", value.name, [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim])

    import onnxruntime as ort
    import numpy as np
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    got = session.run(None, {"token": pose.numpy(), "init": init.numpy()})
    for index, (mine, theirs) in enumerate(zip(got, expected)):
        delta = float(np.abs(mine - theirs.detach().numpy()).max())
        print("output %d diff %.3e" % (index, delta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
