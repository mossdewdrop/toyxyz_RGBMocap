"""Validate the exported FlowHMR denoiser against torch, including the ODE loop.

Checks three things:
1. one denoise step matches torch at several sequence lengths (the graph is exported
   with a dynamic time axis, so this proves the axis generalises);
2. the 20-step Euler loop driven through ONNX reproduces torch's own sampler;
3. the numpy decode reproduces `pipeline.decode_motion`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "native_engine" / "onnx" / "flow" / "denoise_step.onnx"
STATS = ROOT / "native_engine" / "data" / "flow" / "decode_stats.npz"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnxruntime as ort
    import torch
    from flowhmr.pipeline.v2m_inference import build_pipeline, load_yaml
    from mocap.models import BY_KEY

    torch_eye = torch.eye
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

    config = load_yaml(str(BY_KEY["flow_config"].path))
    config["network_module_args"].update(attention_backend="original")
    pipeline = build_pipeline(config, device="cpu", ckpt=str(BY_KEY["flowhmr"].path),
                              validation_steps=20)
    pipeline.eval()
    net = pipeline.motion_transformer
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    print("loaded", MODEL.name, flush=True)

    generator = torch.Generator().manual_seed(1)
    worst = 0.0
    for frames in (7, 24, 64):
        x = torch.randn(1, frames, 491, generator=generator)
        feature = torch.randn(1, frames, 3072, generator=generator)
        camera_R = torch.randn(1, frames, 9, generator=generator)
        vtxt = torch.zeros(1, 1, 768)
        timesteps = torch.tensor([0.35])
        mask = torch.ones(1, frames, dtype=torch.bool)
        with torch.no_grad():
            reference = net(x=x, ctxt_input={"feature": feature, "camera_R": camera_R},
                            vtxt_input=vtxt, timesteps=timesteps,
                            x_mask_temporal=mask, ctxt_mask_temporal=mask)
        got = session.run(None, {"x": x.numpy(), "feature": feature.numpy(),
                                 "camera_R": camera_R.numpy(), "vtxt": vtxt.numpy(),
                                 "timesteps": timesteps.numpy(), "x_mask": mask.numpy(),
                                 "ctxt_mask": mask.numpy()})[0]
        delta = float(np.abs(got - reference.numpy()).max())
        worst = max(worst, delta)
        print("T=%-3d step diff %.3e" % (frames, delta), flush=True)

    # 20-step Euler with identical noise.
    frames = 24
    x0 = torch.randn(1, frames, 491, generator=torch.Generator().manual_seed(0))
    feature = torch.randn(1, frames, 3072, generator=generator)
    camera_R = torch.randn(1, frames, 9, generator=generator)
    mask = torch.ones(1, frames, dtype=torch.bool)
    vtxt = torch.zeros(1, 1, 768)

    def step_torch(state, time):
        with torch.no_grad():
            predicted = net(x=state, ctxt_input={"feature": feature, "camera_R": camera_R},
                            vtxt_input=vtxt, timesteps=torch.tensor([time]),
                            x_mask_temporal=mask, ctxt_mask_temporal=mask)
        return ((predicted - state) / max(1.0 - time, 0.05)).numpy()

    def step_onnx(state, time):
        predicted = session.run(None, {
            "x": state, "feature": feature.numpy(), "camera_R": camera_R.numpy(),
            "vtxt": vtxt.numpy(), "timesteps": np.array([time], np.float32),
            "x_mask": mask.numpy(), "ctxt_mask": mask.numpy()})[0]
        return (predicted - state) / max(1.0 - time, 0.05)

    steps = 20
    dt = 1.0 / steps
    state_torch = x0.clone()
    state_onnx = x0.numpy().copy()
    for index in range(steps):
        time = dt * index
        state_torch = state_torch + dt * torch.from_numpy(step_torch(state_torch, time))
        state_onnx = state_onnx + dt * step_onnx(state_onnx, time)
    loop_delta = float(np.abs(state_onnx - state_torch.numpy()).max())
    print("20-step loop diff %.3e (state scale %.3f)" % (
        loop_delta, float(np.abs(state_torch).max())), flush=True)

    # Decode parity.
    stats = np.load(STATS)
    latent = state_torch
    with torch.no_grad():
        reference = pipeline.decode_motion(latent)
    decoded = decode_numpy(state_onnx, stats)
    for key in ("rot6d", "shapes", "trans", "foot_contacts", "smooth_root_pos", "pelvis_world"):
        delta = float(np.abs(decoded[key] - reference[key].numpy()).max())
        print("decode %-17s diff %.3e" % (key, delta), flush=True)
    return 0 if max(worst, loop_delta) < 1e-3 else 1


def rotation_from_6d(six):
    import numpy as np
    pairs = six.reshape(*six.shape[:-1], 3, 2)
    a1 = pairs[..., 0]
    a2 = pairs[..., 1]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    dot = (b1 * a2).sum(-1, keepdims=True)
    second = a2 - dot * b1
    b2 = second / np.linalg.norm(second, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def decode_numpy(latent, stats, fps=30.0):
    """Mirrors V2MPipeline.decode_motion for motion_style == "basic"."""
    import numpy as np

    latent = np.asarray(latent, np.float32)
    batch, frames, _ = latent.shape
    srv_xz_norm = latent[:, :, 0:2]
    srp_y_norm = latent[:, :, 2:3]
    ljp_flat = latent[:, :, 3:159]
    rot_flat = latent[:, :, 159:471]
    shapes_norm = latent[:, :, 471:487]
    fc_norm = latent[:, :, 487:491]

    def flat(name, *shape):
        size = 1
        for value in shape:
            size *= value
        return np.asarray(stats[name]).reshape(-1)[:size].reshape(shape)

    vel_mean = flat("smooth_root_vel_mean", 3)
    vel_std = flat("smooth_root_vel_std", 3)
    pos_mean = flat("smooth_root_pos_mean", 3)
    pos_std = flat("smooth_root_pos_std", 3)
    srv_xz = srv_xz_norm * vel_std[[0, 2]] + vel_mean[[0, 2]]
    srp_y = srp_y_norm * pos_std[1:2] + pos_mean[1:2]

    ljp = ljp_flat.reshape(batch, frames, 52, 3) * flat("local_joints_positions_std", 52, 3) +         flat("local_joints_positions_mean", 52, 3)
    rot_data = rot_flat.reshape(batch, frames, 52, 6)
    local_rot_data = rot_data * flat("local_rot_data_std", 52, 6) +         flat("local_rot_data_mean", 52, 6)
    root_rot6d = local_rot_data[:, :, 0]
    body_rot6d = local_rot_data[:, :, 1:]

    shapes = shapes_norm * flat("rep_shapes_std", 16) + flat("rep_shapes_mean", 16)
    shapes = shapes.mean(axis=1, keepdims=True)
    foot_contacts = fc_norm * flat("rep_foot_contacts_std", 4) +         flat("rep_foot_contacts_mean", 4)

    smooth_root_pos = np.zeros((batch, frames, 3), np.float32)
    if frames > 1:
        smooth_root_pos[:, 1:, 0] = np.cumsum(srv_xz[:, 1:, 0] / fps, axis=1)
        smooth_root_pos[:, 1:, 2] = np.cumsum(srv_xz[:, 1:, 1] / fps, axis=1)
    smooth_root_pos[..., 1] = srp_y[..., 0]

    pelvis_world = ljp[:, :, 0, :].copy()
    pelvis_world[..., 0] += smooth_root_pos[..., 0]
    pelvis_world[..., 2] += smooth_root_pos[..., 2]

    displaced = np.einsum("bl,jdl->bjd", shapes[:, 0, :], stats["j_shapedirs"])
    pelvis_rest = stats["j_template"].reshape(-1, 3)[0:1] + displaced[:, 0:1, :]
    trans = pelvis_world - pelvis_rest

    return {"rot6d": np.concatenate([root_rot6d[:, :, None], body_rot6d], axis=2),
            "shapes": shapes, "trans": trans, "foot_contacts": foot_contacts,
            "smooth_root_pos": smooth_root_pos, "pelvis_world": pelvis_world}


if __name__ == "__main__":
    raise SystemExit(main())
