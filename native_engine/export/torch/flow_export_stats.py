"""Dump the FlowHMR decode statistics so decoding no longer needs torch.

Reads the buffers the pipeline registers for `decode_motion` and writes them to
native_engine/data/flow/decode_stats.npz.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "data" / "flow" / "decode_stats.npz"

KEYS = ("smooth_root_vel_mean", "smooth_root_vel_std", "smooth_root_pos_mean",
        "smooth_root_pos_std", "local_joints_positions_mean", "local_joints_positions_std",
        "local_rot_data_mean", "local_rot_data_std", "rep_shapes_mean", "rep_shapes_std",
        "rep_foot_contacts_mean", "rep_foot_contacts_std")


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    from flowhmr.pipeline.v2m_inference import build_pipeline, load_yaml
    from mocap.models import BY_KEY

    config = load_yaml(str(BY_KEY["flow_config"].path))
    pipeline = build_pipeline(config, device="cpu", ckpt=None, validation_steps=20)
    pipeline.eval()

    tensors = {}
    for key in KEYS:
        value = getattr(pipeline, key)
        tensors[key] = value.detach().cpu().numpy().reshape(-1).astype(np.float32)
        print("%-30s %d" % (key, tensors[key].size), flush=True)
    model = pipeline.body_model
    tensors["j_template"] = model.j_template.detach().cpu().numpy().astype(np.float32)
    tensors["j_shapedirs"] = model.j_shapedirs.detach().cpu().numpy().astype(np.float32)
    print("j_template", tensors["j_template"].shape, "j_shapedirs",
          tensors["j_shapedirs"].shape, flush=True)
    print("pred_type", pipeline.pred_type, "style", pipeline.motion_style, "fps", pipeline.fps,
          flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **tensors)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
