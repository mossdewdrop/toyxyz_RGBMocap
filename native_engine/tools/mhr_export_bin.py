"""Export MHR parameters and one verification case to a flat binary for the C++ port."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TENSORS = ROOT / "native_engine" / "data" / "mhr_tensors.npz"
CKPT = ROOT / "third_party" / "FlowHMR" / "ckpts" / "sam-3d-body-dinov3" / "assets" / "mhr_model.pt"
OUT = ROOT / "native_engine" / "data" / "mhr"

# Order must match mhr_test.cpp.
PARAMS = (
    "character_torch/parameter_transform/parameter_transform",
    "character_torch/skeleton/joint_translation_offsets",
    "character_torch/skeleton/joint_prerotations",
    "character_torch/skeleton/joint_parents",
    "character_torch/linear_blend_skinning/inverse_bind_pose",
    "character_torch/linear_blend_skinning/skin_indices_flattened",
    "character_torch/linear_blend_skinning/skin_weights_flattened",
    "character_torch/linear_blend_skinning/vert_indices_flattened",
    "character_torch/blend_shape/shape_vectors",
    "character_torch/blend_shape/base_shape",
    "face_expressions_model/shape_vectors",
)


def main() -> int:
    import torch

    tensors = np.load(TENSORS)
    state = torch.jit.load(str(CKPT), map_location="cpu").state_dict()

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    with (OUT / "mhr_params.bin").open("wb") as stream:
        for key in PARAMS:
            array = np.ascontiguousarray(tensors[key], dtype=np.float32)
            manifest.append(f"{key} {array.size}")
            stream.write(struct.pack("<i", array.size))
            stream.write(array.tobytes())
        # Dense view of the sparse corrective projection plus its linear head.
        indices = state["pose_correctives_model.pose_dirs_predictor.0.sparse_indices"]
        weights = state["pose_correctives_model.pose_dirs_predictor.0.sparse_weight"]
        dense = torch.zeros(3000, 750, dtype=torch.float32)
        dense[indices[0].long(), indices[1].long()] = weights
        for name, value in (("correction_projection", dense),
                            ("correction_weight", state["pose_correctives_model.pose_dirs_predictor.2.weight"])):
            array = np.ascontiguousarray(value.numpy(), dtype=np.float32)
            manifest.append(f"{name} {array.size}")
            stream.write(struct.pack("<i", array.size))
            stream.write(array.tobytes())
    (OUT / "mhr_manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print("\n".join(manifest), flush=True)

    module = torch.jit.load(str(CKPT), map_location="cpu")
    generator = torch.Generator().manual_seed(7)
    identity = torch.randn(2, 45, generator=generator) * 0.1
    params = torch.randn(2, 204, generator=generator) * 0.1
    expr = torch.randn(2, 72, generator=generator) * 0.1
    with torch.no_grad():
        verts, skel = module(identity, params, expr, True)

    with (OUT / "mhr_case.bin").open("wb") as stream:
        for array in (identity, params, expr, verts, skel):
            data = np.ascontiguousarray(array.numpy(), dtype=np.float32)
            stream.write(struct.pack("<i", data.size))
            stream.write(data.tobytes())
    print("case: identity 2x45, params 2x204, expr 2x72 -> verts 2x18439x3, skel 2x127x8", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
