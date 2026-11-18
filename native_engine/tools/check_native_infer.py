"""End-to-end check of the native FlowHMR inference path on a real project.

Runs the C++ denoiser plus numpy decode on the project's SAM features and camera,
then reproduces the same sample with torch from the identical starting latent and
compares every decoded field.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"


def run_stage_check() -> int:
    """Drive the real `flowhmr` stage so the dispatch and artifact writes are covered."""
    import json
    import numpy as np

    from mocap import flow_backend

    import torch

    frames = int(torch.load(PROJECT / "flow_tokens.pt", weights_only=True).shape[0])
    rt = np.repeat(np.eye(4, dtype=np.float32).reshape(1, 4, 4), frames, axis=0)
    np.savez_compressed(PROJECT / "flow_camera.npz", camera_RT_yup=rt)
    if not (PROJECT / "flow_placement.json").exists():
        (PROJECT / "flow_placement.json").write_text(json.dumps(
            {"camera_pelvis": [], "intrinsics": np.eye(3).tolist(), "method": "test"}),
            encoding="utf-8")
    messages = []
    result = flow_backend.infer(PROJECT, lambda kind, **data: messages.append((kind, data)))
    for kind, data in messages:
        print(kind, data.get("message", ""), flush=True)
    placed = torch.load(result, weights_only=True)
    print("hmr4d_results", sorted(placed), flush=True)
    for key in ("rot6d", "trans", "shapes"):
        print(" ", key, tuple(placed[key].shape), bool(torch.isfinite(placed[key]).all()),
              flush=True)
    print("scene_offset", placed["scene_offset"].tolist(), flush=True)
    return 0


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    if "--stage" in sys.argv:
        return run_stage_check()
    import numpy as np
    import torch
    from flowhmr.pipeline.v2m_inference import build_pipeline, load_yaml
    from mocap import native_dit
    from mocap.models import BY_KEY

    torch_where = torch.where

    def eye_via_arange(size, dtype=None, device=None):
        index = torch.arange(size, device=device)
        return (index[:, None] == index[None, :]).to(dtype or torch.bool)

    def where_bool_safe(cond, first, second):
        if torch.is_tensor(first) and torch.is_tensor(second) and \
                first.dtype == torch.bool and second.dtype == torch.bool:
            return (cond & first) | (~cond & second)
        return torch_where(cond, first, second)

    torch.eye = eye_via_arange
    torch.where = where_bool_safe

    tokens = torch.load(PROJECT / "flow_tokens.pt", weights_only=True).float()
    frames = int(tokens.shape[0])
    print("project", PROJECT.name, "frames", frames, flush=True)

    # Identity camera rotation: the static-camera case, which leaves relative
    # rotations at identity for every frame.
    camera_R = np.repeat(np.eye(3, dtype=np.float32).reshape(1, 9), frames, axis=0)[None]
    feature = tokens.numpy().reshape(1, frames, -1)
    y0 = native_dit.noise(frames, 0)

    located = native_dit.resolve()
    if located is None:
        raise RuntimeError("native denoiser is not available")
    executable, model, stats_path = located
    stats = np.load(stats_path)
    # CPU provider so the comparison isolates the port from CUDA-vs-CPU kernel differences.
    service = native_dit.DitService(executable, model, gpu=False, steps=20)
    try:
        latent = service.sample(y0, feature, camera_R)
    finally:
        service.close()
    native = native_dit.decode(latent, stats, fps=30.0)
    print("native done", flush=True)

    config = load_yaml(str(BY_KEY["flow_config"].path))
    config["network_module_args"].update(attention_backend="original")
    pipeline = build_pipeline(config, device="cpu", ckpt=str(BY_KEY["flowhmr"].path),
                              validation_steps=20)
    pipeline.eval()
    net = pipeline.motion_transformer
    state = torch.from_numpy(y0.copy())
    mask = torch.ones(1, frames, dtype=torch.bool)
    vtxt = torch.zeros(1, 1, 768)
    feature_t = torch.from_numpy(feature)
    camera_t = torch.from_numpy(camera_R)
    dt = 1.0 / 20
    with torch.no_grad():
        for index in range(20):
            time = dt * index
            predicted = net(x=state, ctxt_input={"feature": feature_t, "camera_R": camera_t},
                            vtxt_input=vtxt, timesteps=torch.tensor([time]),
                            x_mask_temporal=mask, ctxt_mask_temporal=mask)
            state = state + dt * (predicted - state) / max(1.0 - time, dt)
        reference = pipeline.decode_motion(state)

    worst = 0.0
    for key in ("rot6d", "shapes", "trans", "root_rot6d", "body_rot6d",
                "local_joints_positions", "foot_contacts", "smooth_root_pos", "pelvis_world"):
        delta = float(np.abs(native[key] - reference[key].numpy()).max())
        worst = max(worst, delta)
        print("decode %-24s diff %.3e" % (key, delta), flush=True)
    print("worst %.3e" % worst, flush=True)
    return 0 if worst < 1e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
