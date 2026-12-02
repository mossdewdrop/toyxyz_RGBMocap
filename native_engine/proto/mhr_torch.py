"""MHR body model as a plain torch module (replaces the TorchScript module).

Mirrors the numpy prototype exactly: blend shapes, parameter transform, FK,
pose correctives and linear blend skinning, all with traceable tensor ops so
the decoder + head can be exported to ONNX.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = 0.69314718246459961


def quat_from_euler_xyz(angles: torch.Tensor) -> torch.Tensor:
    x, y, z = angles[..., 0:1] * 0.5, angles[..., 1:2] * 0.5, angles[..., 2:3] * 0.5
    sx, cx = torch.sin(x), torch.cos(x)
    sy, cy = torch.sin(y), torch.cos(y)
    sz, cz = torch.sin(z), torch.cos(z)
    return torch.cat([
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dim=-1)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = torch.stack([
        1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
        2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
    ], dim=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


class MHRDemo(nn.Module):
    """Same forward contract as the TorchScript MHRDemo."""

    def __init__(self, scripted: nn.Module):
        super().__init__()
        state = scripted.state_dict()
        self.register_buffer("parameter_transform", state["character_torch.parameter_transform.parameter_transform"])
        self.register_buffer("joint_translation_offsets", state["character_torch.skeleton.joint_translation_offsets"])
        self.register_buffer("joint_prerotations", state["character_torch.skeleton.joint_prerotations"])
        self.register_buffer("joint_parents", state["character_torch.skeleton.joint_parents"].long())
        self.register_buffer("inverse_bind_pose", state["character_torch.linear_blend_skinning.inverse_bind_pose"])
        self.register_buffer("skin_indices", state["character_torch.linear_blend_skinning.skin_indices_flattened"].long())
        self.register_buffer("skin_weights", state["character_torch.linear_blend_skinning.skin_weights_flattened"])
        self.register_buffer("vert_indices", state["character_torch.linear_blend_skinning.vert_indices_flattened"].long())
        # Dense (vertex, joint) weights so skinning needs no duplicate-index scatter.
        dense_skin = torch.zeros(state["character_torch.mesh.rest_vertices"].shape[0], 127,
                                 dtype=torch.float32,
                                 device=state["character_torch.linear_blend_skinning.skin_indices_flattened"].device)
        dense_skin.index_put_(
            (state["character_torch.linear_blend_skinning.vert_indices_flattened"].long(),
             state["character_torch.linear_blend_skinning.skin_indices_flattened"].long()),
            state["character_torch.linear_blend_skinning.skin_weights_flattened"], accumulate=True)
        self.register_buffer("skin_matrix", dense_skin)

        # Dense view of the sparse pose-corrective projection.
        predictor = getattr(scripted.pose_correctives_model.pose_dirs_predictor, "0")
        indices = state["pose_correctives_model.pose_dirs_predictor.0.sparse_indices"]
        rows, cols = (int(v) for v in predictor.sparse_shape)
        sparse = torch.zeros(rows, cols, dtype=torch.float32, device=indices.device)
        sparse[indices[0].long(), indices[1].long()] = state["pose_correctives_model.pose_dirs_predictor.0.sparse_weight"]
        self.register_buffer("correction_projection", sparse)
        self.register_buffer("correction_weight", state["pose_correctives_model.pose_dirs_predictor.2.weight"])
        bias = state.get("pose_correctives_model.pose_dirs_predictor.2.bias")
        self.register_buffer("correction_bias", bias if bias is not None else torch.zeros(0))
        self.has_correction_bias = bias is not None

        self.register_buffer("blend_vectors", state["character_torch.blend_shape.shape_vectors"])
        self.register_buffer("base_shape", state["character_torch.blend_shape.base_shape"])
        self.register_buffer("face_vectors", state["face_expressions_model.shape_vectors"])
        # Tree levels let the FK run one vectorised pass per level instead of one
        # Python iteration per joint, which is what made the exported graph huge.
        parents = self.joint_parents
        depth = torch.zeros_like(parents)
        for joint in range(parents.shape[0]):
            parent = int(parents[joint])
            depth[joint] = 0 if parent < 0 or parent == joint else depth[parent] + 1
        self.register_buffer("joint_depth", depth)
        self.register_buffer("joint_parents_safe", parents.clamp(min=0))

    def _blend(self, identity_coeffs):
        return torch.einsum("nvd,...n->...vd", self.blend_vectors, identity_coeffs) + self.base_shape

    def _face(self, face_expr_coeffs):
        return torch.einsum("nvd,...n->...vd", self.face_vectors, face_expr_coeffs)

    def forward(self, identity_coeffs, model_parameters, face_expr_coeffs, apply_correctives=True):
        identity_rest = self._blend(identity_coeffs)
        joint_parameters = torch.einsum(
            "dn,...n->...d", self.parameter_transform,
            torch.cat([model_parameters, torch.zeros_like(identity_coeffs)], dim=1))
        world = self._skeleton_state(joint_parameters)
        unposed = identity_rest + self._face(face_expr_coeffs)
        if apply_correctives:
            unposed = unposed + self._correctives(joint_parameters)
        return self._skin(world, unposed), world

    # -- pieces ------------------------------------------------------------
    def _skeleton_state(self, joint_parameters):
        shaped = joint_parameters.reshape(joint_parameters.shape[0], -1, 7)
        translation = shaped[..., 0:3] + self.joint_translation_offsets
        rotation = quat_mul(self.joint_prerotations, quat_from_euler_xyz(shaped[..., 3:6]))
        scale = torch.exp(shaped[..., 6:7] * LN2)

        parents = self.joint_parents_safe
        depth = self.joint_depth
        world_t, world_q, world_s = translation, rotation, scale
        for level in range(1, int(depth.max()) + 1):
            active = (depth == level)[None, :, None]
            parent_t = world_t.index_select(1, parents)
            parent_q = world_q.index_select(1, parents)
            parent_s = world_s.index_select(1, parents)
            composed_t = parent_t + parent_s * torch.einsum(
                "bjkl,bjl->bjk", quat_to_matrix(parent_q), translation)
            composed_q = quat_mul(parent_q, rotation)
            composed_s = parent_s * scale
            world_t = torch.where(active, composed_t, world_t)
            world_q = torch.where(active, composed_q, world_q)
            world_s = torch.where(active, composed_s, world_s)
        return torch.cat([world_t, world_q, world_s], dim=-1)

    def _correctives(self, joint_parameters):
        shaped = joint_parameters.reshape(joint_parameters.shape[0], -1, 7)
        matrices = quat_to_matrix(quat_from_euler_xyz(shaped[:, 2:, 3:6]))
        six = torch.cat([matrices[..., :, 0], matrices[..., :, 1]], dim=-1)
        six = six.clone()
        six[..., 0] -= 1.0
        six[..., 4] -= 1.0
        features = six.reshape(six.shape[0], -1)
        hidden = F.relu(F.linear(features, self.correction_projection))
        out = F.linear(hidden, self.correction_weight,
                       self.correction_bias if self.has_correction_bias else None)
        return out.reshape(out.shape[0], -1, 3)

    def _skin(self, world, unposed):
        """Dense LBS: index_add has duplicate indices, which ONNX cannot express."""
        bind_q = self.inverse_bind_pose[:, 3:7][None].expand(world.shape[0], -1, -1)
        bind_s = self.inverse_bind_pose[:, 7:8][None]
        bind_t = self.inverse_bind_pose[:, 0:3]

        dq = quat_mul(world[:, :, 3:7], bind_q)
        delta_rotation = quat_to_matrix(dq)                      # (B,J,3,3)
        delta_scale = world[:, :, 7:8] * bind_s                  # (B,J,1)
        rotated_bind = torch.einsum("bjkl,jl->bjk", quat_to_matrix(world[:, :, 3:7]), bind_t)
        delta_translation = world[:, :, 0:3] + world[:, :, 7:8] * rotated_bind

        scaled = delta_scale[:, :, :, None] * delta_rotation     # (B,J,3,3)
        per_vertex = torch.einsum("vj,bjkl->bvkl", self.skin_matrix, scaled)
        rotated = torch.einsum("bvkl,bvl->bvk", per_vertex, unposed)
        translation = torch.einsum("vj,bjk->bvk", self.skin_matrix, delta_translation)
        return rotated + translation


def install(model):
    """Replace every TorchScript MHR (body head and hand head) with the plain module."""
    installed = []
    for name in ("head_pose", "head_pose_hand"):
        head = getattr(model, name, None)
        if head is None or not hasattr(head, "mhr") or isinstance(head.mhr, MHRDemo):
            continue
        reference = next(head.parameters())
        head.mhr = MHRDemo(head.mhr).to(device=reference.device, dtype=reference.dtype)
        installed.append(name)
    return installed
