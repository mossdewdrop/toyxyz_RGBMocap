"""Convert the VGGT camera graph to fp16.

fp32 costs 4.2 GiB of committed RAM while the service loads, which is what tripped
the app's commit-headroom guard on a machine with a large pagefile already in use.
fp16 halves both the RAM footprint and the VRAM copy, and ORT has native fp16 Conv
kernels. Inputs and outputs stay fp32 so the driver is unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "export"))
FLOW = ROOT / "native_engine" / "onnx" / "flow"
SOURCE = FLOW / "vggt_pose_enc.onnx"
TARGET = FLOW / "vggt_pose_enc_fp16.onnx"
DATA = FLOW / "vggt_pose_enc_fp16.data"


def main() -> int:
    import onnx
    from onnxconverter_common import float16

    from sam_export_fp16 import fix_range_nodes

    print("loading", SOURCE.name, flush=True)
    model = onnx.load(str(SOURCE))
    for item in model.graph.initializer:
        item.ClearField("external_data")
        item.data_location = 0
    print("nodes %d" % len(model.graph.node), flush=True)

    # Shape inference returns an empty graph on models this large.
    converted = float16.convert_float_to_float16(model, keep_io_types=True,
                                                 disable_shape_infer=True)
    if not converted.graph.node:
        raise SystemExit("conversion produced an empty graph")
    del model
    ranges = fix_range_nodes(converted.graph)
    empty = [node.name for node in converted.graph.node
             if any(value == "" for value in node.input)]
    DATA.unlink(missing_ok=True)
    onnx.save_model(converted, str(TARGET), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=DATA.name, size_threshold=1024)
    print("%s nodes=%d empty=%d range=%d graph=%.1f MB data=%.2f GB" % (
        TARGET.name, len(converted.graph.node), len(empty), ranges,
        TARGET.stat().st_size / 1e6, DATA.stat().st_size / 1e9), flush=True)
    if empty:
        print("dangling inputs:", empty[:5], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
