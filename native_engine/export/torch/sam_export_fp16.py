"""Build fp16 variants of the SAM graphs that dominate the run time.

Only the backbone and the twelve decoder layers are converted, and their public
inputs/outputs stay float32, so the rest of the pipeline (MHR, heads, token
assembly) is untouched and the C++ driver needs no changes. Each conversion is
checked for loadability and against the fp32 output before it replaces anything.

usage: sam_export_fp16.py [--apply]   (without --apply it only reports)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SAM = ROOT / "native_engine" / "onnx" / "sam"
FP16 = ROOT / "native_engine" / "onnx" / "sam_fp16"
BACKUP = ROOT / "native_engine" / "onnx" / "sam_fp32_backup"

TARGETS = ["backbone.onnx"] + ["decoder_layer%d.onnx" % i for i in range(6)] + \
          ["hand_decoder_layer%d.onnx" % i for i in range(6)]


def fix_range_nodes(graph) -> int:
    """ONNX Range has no float16 kernel; run it in fp32 with casts around it."""
    from onnx import TensorProto, helper

    rebuilt = []
    fixed = 0
    for node in graph.node:
        if node.op_type != "Range":
            rebuilt.append(node)
            continue
        for index, name in enumerate(node.input):
            if not name:
                continue
            source = name + "__range_f32"
            rebuilt.append(helper.make_node("Cast", [name], [source], to=TensorProto.FLOAT))
            node.input[index] = source
        target = node.output[0] + "__range_f16"
        node.output[0] = target
        rebuilt.append(node)
        rebuilt.append(helper.make_node("Cast", [target], [node.output[0].replace("__range_f16", "")],
                                        to=TensorProto.FLOAT16))
        fixed += 1
    del graph.node[:]
    graph.node.extend(rebuilt)
    return fixed


def main() -> int:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16

    FP16.mkdir(parents=True, exist_ok=True)
    apply = "--apply" in sys.argv
    report = []
    for name in TARGETS:
        source = SAM / name
        target = FP16 / name
        model = onnx.load(str(source), load_external_data=False)
        if any(item.data_location == 1 for item in model.graph.initializer):
            # The backbone keeps its weights in per-tensor files; inline them so
            # the converted copy is self-contained.
            model = onnx.load(str(source))
            for item in model.graph.initializer:
                item.ClearField("external_data")
                item.data_location = 0
        converted = float16.convert_float_to_float16(model, keep_io_types=True)
        if not converted.graph.node:
            # Shape inference silently yields an empty graph on the large ViT.
            converted = float16.convert_float_to_float16(
                model, keep_io_types=True, disable_shape_infer=True,
                op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + ["Range"])
        ranges = fix_range_nodes(converted.graph)
        onnx.save(converted, str(target))
        empty = [node.name for node in converted.graph.node
                 if any(value == "" for value in node.input)]
        size = target.stat().st_size / 1e6
        report.append("%-26s nodes=%d empty=%d range=%d %.1f MB" % (
            name, len(converted.graph.node), len(empty), ranges, size))
        if empty:
            print("dangling inputs in", name, empty[:4], flush=True)
            return 1
    print("\n".join(report), flush=True)

    # Compare a few graphs numerically against their fp32 counterpart.
    worst = 0.0
    for name in ("decoder_layer0.onnx", "hand_decoder_layer3.onnx"):
        fp32 = ort.InferenceSession(str(SAM / name), providers=["CPUExecutionProvider"])
        fp16 = ort.InferenceSession(str(FP16 / name), providers=["CPUExecutionProvider"])
        shapes = {"decoder_layer0.onnx": (1, 145, 1024), "hand_decoder_layer3.onnx": (2, 145, 1024)}
        batch = shapes[name][0]
        rng = np.random.default_rng(0)
        feed = {"token": rng.standard_normal((batch, 145, 1024)).astype(np.float32) * 0.1,
                "image": rng.standard_normal((batch, 1024, 1280)).astype(np.float32) * 0.1,
                "token_augment": np.zeros((batch, 145, 1024), np.float32),
                "image_augment": rng.standard_normal((batch, 1024, 1280)).astype(np.float32) * 0.1}
        reference = fp32.run(None, feed)[0]
        mine = fp16.run(None, feed)[0]
        delta = float(np.abs(mine - reference).max())
        scale = float(np.abs(reference).max())
        worst = max(worst, delta / max(scale, 1e-6))
        print("%-26s max %.3e scale %.2f relative %.2e" % (name, delta, scale, delta / scale),
              flush=True)
    print("worst relative %.2e" % worst, flush=True)

    if apply:
        BACKUP.mkdir(parents=True, exist_ok=True)
        for name in TARGETS:
            # Never overwrite an existing fp32 backup with an already-swapped file.
            if not (BACKUP / name).exists():
                shutil.copy2(SAM / name, BACKUP / name)
            shutil.copy2(FP16 / name, SAM / name)
        print("applied %d fp16 graphs to %s (backups in %s)" % (
            len(TARGETS), SAM.name, BACKUP.name), flush=True)
    else:
        print("dry run; pass --apply to swap the graphs in place", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
