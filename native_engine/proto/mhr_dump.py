"""Dump MHR parameter tensors to npz so the numpy prototype can run without torch."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "third_party" / "FlowHMR" / "ckpts" / "sam-3d-body-dinov3" / "assets" / "mhr_model.pt"
OUT = ROOT / "native_engine" / "data" / "mhr_tensors.npz"

KEYS = (
    "character_torch.blend_shape.shape_vectors",
    "character_torch.blend_shape.base_shape",
    "face_expressions_model.shape_vectors",
    "character_torch.parameter_transform.parameter_transform",
    "character_torch.skeleton.joint_translation_offsets",
    "character_torch.skeleton.joint_prerotations",
    "character_torch.skeleton.joint_parents",
    "character_torch.skeleton.pmi",
    "character_torch.mesh.rest_vertices",
    "character_torch.linear_blend_skinning.inverse_bind_pose",
    "character_torch.linear_blend_skinning.skin_indices_flattened",
    "character_torch.linear_blend_skinning.skin_weights_flattened",
    "character_torch.linear_blend_skinning.vert_indices_flattened",
    "pose_correctives_model.pose_dirs_predictor.0.sparse_indices",
    "pose_correctives_model.pose_dirs_predictor.0.sparse_weight",
    "pose_correctives_model.pose_dirs_predictor.0.sparse_shape",
    "pose_correctives_model.pose_dirs_predictor.2.weight",
    "pose_correctives_model.pose_dirs_predictor.2.bias",
)


def main() -> int:
    import numpy as np
    import torch

    module = torch.jit.load(str(CKPT), map_location="cpu")
    state = module.state_dict()
    tensors = {}
    for key in KEYS:
        if key not in state:
            print("MISSING", key, flush=True)
            continue
        value = state[key]
        tensors[key.replace(".", "/")] = value.detach().cpu().numpy()
        print(f"{key}: {tuple(value.shape)} {value.dtype}", flush=True)

    # pmi is split by a private size list; keep the raw list for reference.
    skeleton = module.character_torch.skeleton
    sizes = getattr(skeleton, "_pmi_buffer_sizes", None)
    if sizes is not None:
        tensors["character_torch/skeleton/pmi_sizes"] = np.asarray(list(sizes), dtype=np.int64)
        print("pmi_buffer_sizes", list(sizes), flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **tensors)
    print("saved", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
