"""NumPy re-implementation of the MHR body model (prototype for the C++ port).

Every stage is compared against the TorchScript module so the conventions
(quaternion order, Euler order, FK composition, LBS) are pinned down by data
rather than by assumption.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TENSORS = ROOT / "native_engine" / "data" / "mhr_tensors.npz"
CKPT = ROOT / "third_party" / "FlowHMR" / "ckpts" / "sam-3d-body-dinov3" / "assets" / "mhr_model.pt"
LN2 = np.float32(0.69314718246459961)


def load():
    data = np.load(TENSORS)
    return {key: data[key] for key in data.files}


def einsum_batch_shape(t, coeffs):
    """(n, V, 3) x (..., n) -> (..., V, 3)"""
    return np.einsum("nvd,...n->...vd", t, coeffs, optimize=True)


def quat_from_euler_xyz(angles):
    """XYZ intrinsic Euler (radians) -> quaternion, xyzw."""
    x, y, z = angles[..., 0] * 0.5, angles[..., 1] * 0.5, angles[..., 2] * 0.5
    sx, cx = np.sin(x), np.cos(x)
    sy, cy = np.sin(y), np.cos(y)
    sz, cz = np.sin(z), np.cos(z)
    return np.stack([
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ], axis=-1)


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def quat_to_matrix(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.stack([
        1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
        2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
    ], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def joint_parameters(t, model_parameters):
    """(B, 204) + zeros(45) -> (B, 889) via the dense parameter transform."""
    coeffs = np.concatenate([model_parameters, np.zeros_like(model_parameters[..., :45])], axis=-1)
    matrix = t["character_torch/parameter_transform/parameter_transform"]
    return np.einsum("dn,...n->...d", matrix, coeffs, optimize=True)


def local_state(t, jp):
    """(B, 889) -> (B, 127, 8) of (translation, quaternion xyzw, scale)."""
    shaped = jp.reshape(jp.shape[0], -1, 7)
    translation = shaped[..., 0:3] + t["character_torch/skeleton/joint_translation_offsets"]
    rotation = quat_mul(t["character_torch/skeleton/joint_prerotations"],
                        quat_from_euler_xyz(shaped[..., 3:6]))
    scale = np.exp(shaped[..., 6:7] * LN2)
    return np.concatenate([translation, rotation, scale], axis=-1)


def fk(t, local):
    """Compose local states into world states using joint_parents."""
    parents = t["character_torch/skeleton/joint_parents"]
    count = local.shape[1]
    out = np.array(local, copy=True)
    for joint in range(count):
        parent = int(parents[joint])
        if parent < 0 or parent == joint:
            continue
        pt, pq, ps = out[:, parent, 0:3], out[:, parent, 3:7], out[:, parent, 7:8]
        lt, lq, ls = local[:, joint, 0:3], local[:, joint, 3:7], local[:, joint, 7:8]
        rot = quat_to_matrix(pq)
        out[:, joint, 0:3] = pt + ps * np.einsum("bij,bj->bi", rot, lt)
        out[:, joint, 3:7] = quat_mul(pq, lq)
        out[:, joint, 7:8] = ps * ls
    return out


def pose_features(t, jp):
    shaped = jp.reshape(jp.shape[0], -1, 7)
    angles = shaped[:, 2:, 3:6]
    matrices = quat_to_matrix(quat_from_euler_xyz(angles))
    six = np.concatenate([matrices[..., :, 0], matrices[..., :, 1]], axis=-1)
    six[..., 0] -= 1.0
    six[..., 4] -= 1.0
    return six.reshape(six.shape[0], -1)


def correctives(t, jp):
    feats = pose_features(t, jp)
    indices = t["pose_correctives_model/pose_dirs_predictor/0/sparse_indices"]
    weights = t["pose_correctives_model/pose_dirs_predictor/0/sparse_weight"]
    dense = np.zeros((3000, feats.shape[1]), dtype=np.float32)
    np.add.at(dense, (indices[0], indices[1]), weights)
    hidden = np.maximum(dense @ feats.T, 0).T
    out = hidden @ t["pose_correctives_model/pose_dirs_predictor/2/weight"].T
    return out.reshape(out.shape[0], -1, 3)


def skin(t, unposed, world):
    indices = t["character_torch/linear_blend_skinning/skin_indices_flattened"]
    weights = t["character_torch/linear_blend_skinning/skin_weights_flattened"]
    verts = t["character_torch/linear_blend_skinning/vert_indices_flattened"]
    bind = t["character_torch/linear_blend_skinning/inverse_bind_pose"]

    batch = unposed.shape[0]
    out = np.zeros((batch, unposed.shape[1], 3), dtype=np.float32)
    for j in range(world.shape[1]):
        # inverse_bind_pose already stores the inverse transform, so it is
        # composed directly (no second inversion).
        wt, wq, ws = world[:, j, 0:3], world[:, j, 3:7], world[:, j, 7:8]
        bt, bq, bs = bind[j, 0:3], bind[j, 3:7], bind[j, 7]
        dq = quat_mul(wq, np.broadcast_to(bq, wq.shape))
        ds = ws * bs
        dt = (wt + ws * np.einsum("bij,j->bi", quat_to_matrix(wq), bt)).reshape(batch, 1, 3)
        ds = ds.reshape(batch, 1, 1)
        mask = np.flatnonzero(indices == j)
        if not len(mask):
            continue
        v = verts[mask]
        w = weights[mask].reshape(1, -1, 1)
        points = np.einsum("bij,bvj->bvi", quat_to_matrix(dq), unposed[:, v])
        contribution = w * (dt + ds * points)
        rows = np.arange(batch)[:, None]
        for k in range(3):
            np.add.at(out[:, :, k], (rows, v[None, :]), contribution[:, :, k])
    return out


def main() -> int:
    import torch

    data = load()
    module = torch.jit.load(str(CKPT), map_location="cpu")
    generator = torch.Generator().manual_seed(0)
    model_params = torch.randn(2, 204, generator=generator) * 0.1
    identifier = torch.randn(2, 45, generator=generator) * 0.1
    expr = torch.randn(2, 72, generator=generator) * 0.1

    body = module.character_torch
    jp_t = body.model_parameters_to_joint_parameters(
        torch.cat([model_params, torch.zeros_like(identifier)], 1))
    print("jp parity", np.abs(jp_t.numpy() - joint_parameters(data, model_params.numpy())).max(), flush=True)

    local_t = body.joint_parameters_to_local_skeleton_state(jp_t)
    local_n = local_state(data, jp_t.numpy())
    print("local parity", np.abs(local_t.numpy() - local_n).max(), flush=True)

    world_t = body.joint_parameters_to_skeleton_state(jp_t)
    world_n = fk(data, local_n)
    print("world parity", np.abs(world_t.numpy() - world_n).max(), flush=True)

    feats_t = module.pose_correctives_model._pose_features_from_joint_params(jp_t)
    feats_n = pose_features(data, jp_t.numpy())
    print("pose features parity", np.abs(feats_t.numpy() - feats_n).max(), flush=True)

    corr_t = module.pose_correctives_model(jp_t).reshape(2, -1, 3)
    corr_n = correctives(data, jp_t.numpy())
    print("correctives parity", np.abs(corr_t.numpy() - corr_n).max(), flush=True)

    unposed_t = (einsum_batch_shape(data["character_torch/blend_shape/shape_vectors"], identifier.numpy())
                 + data["character_torch/blend_shape/base_shape"]
                 + einsum_batch_shape(data["face_expressions_model/shape_vectors"], expr.numpy())
                 + corr_t.numpy())
    verts_t, skel_t = module(identifier, model_params, expr, True)
    verts_n = skin(data, unposed_t, world_n)
    print("verts parity", np.abs(verts_t.numpy() - verts_n).max(), flush=True)
    print("skel parity", np.abs(skel_t.numpy() - world_n).max(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
