"""Emit the ONNX I/O contract for the SAM driver as JSON.

Graph names, input names and shapes are what `sam_prototype_full.py` feeds; keeping
them in one place lets the C++ driver fail loudly on a stale export instead of
silently binding the wrong tensor.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONNX = ROOT / "native_engine" / "onnx" / "sam"
OUT = ONNX / "manifest.json"

GRAPHS = [
    "backbone.onnx", "token_init.onnx", "decoder_norm.onnx",
    "head_front.onnx", "mhr_plain.onnx", "head_tail.onnx",
    "camera_project.onnx", "keypoint_update.onnx",
    "hand_box_head.onnx", "hand_token_pieces.onnx", "hand_image_cond.onnx",
    "hand_decoder_norm.onnx", "hand_head_front.onnx", "hand_head_tail.onnx",
    "hand_camera_project.onnx", "hand_keypoint_update.onnx",
] + ["decoder_layer%d.onnx" % i for i in range(6)] + \
    ["hand_decoder_layer%d.onnx" % i for i in range(6)]


def describe(path: Path) -> dict:
    import onnx

    model = onnx.load(str(path), load_external_data=False)

    def side(values):
        out = []
        for value in values:
            kind = value.type.tensor_type
            dims = []
            for dim in kind.shape.dim:
                dims.append(dim.dim_value if dim.dim_value else dim.dim_param or "?")
            out.append({"name": value.name, "dims": dims,
                        "elem": onnx.TensorProto.DataType.Name(kind.elem_type)})
        return out

    return {"inputs": side(model.graph.input), "outputs": side(model.graph.output),
            "bytes": path.stat().st_size}


def main() -> int:
    manifest = {}
    for name in GRAPHS:
        path = ONNX / name
        if not path.is_file():
            print("missing %s" % name, file=sys.stderr)
            return 1
        manifest[name] = describe(path)
    OUT.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for name, spec in manifest.items():
        print("%-26s in  %s" % (name, [(i["name"], i["dims"]) for i in spec["inputs"]]))
        print("%-26s out %s" % ("", [(o["name"], o["dims"]) for o in spec["outputs"]]))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
