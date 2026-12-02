"""Functional (mutation-free) replacement for MHRHead._head_forward_core.

The original zeroes pose parameters and flips axes in place, which the ONNX
exporter rewrites into a graph with dangling inputs. This version is pure and
numerically identical.
"""
from __future__ import annotations

import sys
import types

import torch


def _helpers(head):
    module = sys.modules[type(head).__module__]
    return module


def make_core():
    def core(self, x, init_estimate=None):
        helpers = _helpers(self)
        pred = self.proj(x)
        if init_estimate is not None:
            pred = pred + init_estimate

        count = 6
        global_rot_6d = pred[:, :count]
        global_rot_euler = helpers.rotmat_to_euler_ZYX(helpers.rot6d_to_rotmat(global_rot_6d))
        global_trans = torch.zeros_like(global_rot_euler)

        pred_pose_cont = pred[:, count:count + self.body_cont_dim]
        count += self.body_cont_dim
        euler = helpers.compact_cont_to_model_params_body_fast(pred_pose_cont)
        width = euler.shape[1]
        zeroed = set(int(i) for i in helpers.mhr_param_hand_idxs)
        keep = torch.tensor(
            [0.0 if (i in zeroed or i >= width - 3) else 1.0 for i in range(width)],
            dtype=euler.dtype, device=euler.device)
        pred_pose_euler = euler * keep

        pred_shape = pred[:, count:count + self.num_shape_comps]
        count += self.num_shape_comps
        pred_scale = pred[:, count:count + self.num_scale_comps]
        count += self.num_scale_comps
        pred_hand = pred[:, count:count + self.num_hand_comps * 2]
        count += self.num_hand_comps * 2
        pred_face = pred[:, count:count + self.num_face_comps] * 0

        verts, j3d, jcoords, mhr_model_params, joint_global_rots = self._mhr_forward_core(
            global_trans=global_trans,
            global_rot=global_rot_euler,
            body_pose_params=pred_pose_euler,
            hand_pose_params=pred_hand,
            scale_params=pred_scale,
            shape_params=pred_shape,
            expr_params=pred_face,
            return_keypoints=True,
        )

        j3d = j3d[:, :70]
        sign = torch.tensor([1.0, -1.0, -1.0], dtype=pred.dtype, device=pred.device)
        if verts is not None:
            verts = verts * sign
        j3d = j3d * sign
        if jcoords is not None:
            jcoords = jcoords * sign

        return (global_rot_6d, global_rot_euler, pred_pose_cont, pred_pose_euler,
                pred_shape, pred_scale, pred_hand, pred_face,
                verts, j3d, jcoords, mhr_model_params, joint_global_rots)

    return core


def make_slim_core():
    """Mutation-free `_head_forward_core_slim` (intermediate decoder layers)."""

    def slim(self, x, init_estimate=None):
        helpers = _helpers(self)
        pred = self.proj(x)
        if init_estimate is not None:
            pred = pred + init_estimate

        count = 6
        global_rot_6d = pred[:, :count]
        global_rot_euler = helpers.rotmat_to_euler_ZYX(helpers.rot6d_to_rotmat(global_rot_6d))
        global_trans = torch.zeros_like(global_rot_euler)

        pred_pose_cont = pred[:, count:count + self.body_cont_dim]
        count += self.body_cont_dim
        euler = helpers.compact_cont_to_model_params_body_fast(pred_pose_cont)
        width = euler.shape[1]
        zeroed = set(int(i) for i in helpers.mhr_param_hand_idxs)
        keep = torch.tensor(
            [0.0 if (i in zeroed or i >= width - 3) else 1.0 for i in range(width)],
            dtype=euler.dtype, device=euler.device)
        pred_pose_euler = euler * keep

        pred_shape = pred[:, count:count + self.num_shape_comps]
        count += self.num_shape_comps
        pred_scale = pred[:, count:count + self.num_scale_comps]
        count += self.num_scale_comps
        pred_hand = pred[:, count:count + self.num_hand_comps * 2]
        count += self.num_hand_comps * 2
        pred_face = pred[:, count:count + self.num_face_comps] * 0

        _verts, j3d, _jcoords, _params, _rots = self._mhr_forward_core(
            global_trans=global_trans,
            global_rot=global_rot_euler,
            body_pose_params=pred_pose_euler,
            hand_pose_params=pred_hand,
            scale_params=pred_scale,
            shape_params=pred_shape,
            expr_params=pred_face,
            return_keypoints=True,
            slim_mode=True,
        )
        sign = torch.tensor([1.0, -1.0, -1.0], dtype=pred.dtype, device=pred.device)
        return global_rot_6d, pred_pose_cont, j3d[:, :70] * sign

    return slim


def make_replace_hands():
    """Mutation-free replace_hands_in_pose (index_put instead of column assignment)."""

    def replace(self, full_pose_params, hand_pose_params):
        helpers = _helpers(self)
        batch = hand_pose_params.shape[0]
        left, right = torch.split(hand_pose_params, [self.num_hand_pose_comps, self.num_hand_pose_comps],
                                  dim=1)
        both = torch.cat([left, right], dim=0)
        device = full_pose_params.device
        mean = self.hand_pose_mean.to(device)
        comps = self.hand_pose_comps.to(device)
        decoded = mean + both.mm(comps)
        params = helpers.compact_cont_to_model_params_hand_fast(decoded)
        left_params = params[:batch]
        right_params = params[batch:]

        # Static gather over the concatenation avoids ScatterND entirely.
        if replace.permutation is None:
            width = full_pose_params.shape[-1]
            left_cols = [int(c) for c in self.hand_joint_idxs_left]
            right_cols = [int(c) for c in self.hand_joint_idxs_right]
            source = {}
            for position, column in enumerate(left_cols):
                source[column] = width + position
            for position, column in enumerate(right_cols):
                source[column] = width + len(left_cols) + position
            replace.permutation = torch.tensor(
                [source.get(column, column) for column in range(width)], dtype=torch.long)
        merged = torch.cat([full_pose_params, left_params, right_params], dim=-1)
        return merged[..., replace.permutation.to(device)]

    replace.permutation = None
    return replace


def rotmat_to_euler_zyx(rotmat):
    """Functional replacement for the in-place `rotmat_to_euler_ZYX` helper."""
    m00, m10, m20 = rotmat[..., 0, 0], rotmat[..., 1, 0], rotmat[..., 2, 0]
    m11, m21, m12, m22 = rotmat[..., 1, 1], rotmat[..., 2, 1], rotmat[..., 1, 2], rotmat[..., 2, 2]
    sy = torch.clamp(-m20, -1.0, 1.0)
    y = torch.asin(sy)
    cy = torch.sqrt(1.0 - sy * sy)
    singular = cy < 1e-6
    z = torch.where(singular, torch.zeros_like(y), torch.atan2(m10, m00))
    x = torch.where(singular, torch.atan2(-m12, m11), torch.atan2(m21, m22))
    return torch.stack([z, y, x], dim=-1)


def safe_normalize(x, p=2.0, dim=1, eps=1e-12):
    """Same math as F.normalize, without the exporter-hostile clamp/where form."""
    norm = torch.norm(x, p=p, dim=dim, keepdim=True).clamp_min(eps)
    return x / norm


def make_body_cont_converter(utils):
    """Mutation-free `compact_cont_to_model_params_body_fast`."""

    def convert(body_pose_cont):
        num_3dof = utils._BODY_NUM_3DOF
        num_1dof = utils._BODY_NUM_1D0F if hasattr(utils, "_BODY_NUM_1D0F") else utils._BODY_NUM_1DOF
        head = 2 * num_3dof
        cont_3dofs = body_pose_cont[..., :head]
        cont_1dofs = body_pose_cont[..., head:head + 2 * num_1dof]
        cont_trans = body_pose_cont[..., head + 2 * num_1dof:]

        params_3dofs = utils._batchXYZfrom6D_jit(cont_3dofs.unflatten(-1, (-1, 6))).flatten(-2, -1)
        pairs = cont_1dofs.unflatten(-1, (-1, 2))
        params_1dofs = torch.atan2(pairs[..., -2], pairs[..., -1])

        # The three column sets partition the 133 outputs, so the scatter is a
        # permutation: gather with a static index instead (no ScatterND).
        flat = torch.cat([params_3dofs, params_1dofs, cont_trans], dim=-1)
        if convert.permutation is None:
            index = utils._get_body_cached_idx(torch.device("cpu"))
            widths = [index["3dof_flat"].numel(), index["1dof_rot"].numel(),
                      index["1dof_trans"].numel()]
            if sum(widths) != 133 or flat.shape[-1] != 133:
                raise RuntimeError("body parameter conversion is not a pure permutation")
            order = torch.cat([index["3dof_flat"], index["1dof_rot"], index["1dof_trans"]]).long()
            inverse = torch.empty(133, dtype=torch.long)
            inverse[order] = torch.arange(133, dtype=torch.long)
            convert.permutation = inverse
        return flat[..., convert.permutation.to(flat.device)]

    convert.permutation = None
    return convert


def batch_xyz_from_6d(poses):
    """Functional replacement for `_batchXYZfrom6D_jit` (no empty + column writes)."""
    x_raw = poses[..., :3]
    y_raw = poses[..., 3:]
    col0 = x_raw / (torch.norm(x_raw, dim=-1, keepdim=True) + 1e-8)
    z_tmp = torch.cross(col0, y_raw, dim=-1)
    col2 = z_tmp / (torch.norm(z_tmp, dim=-1, keepdim=True) + 1e-8)
    col1 = torch.cross(col2, col0, dim=-1)
    c0_0, c0_1, c0_2 = col0[..., 0], col0[..., 1], col0[..., 2]
    c1_2, c2_2 = col1[..., 2], col2[..., 2]
    sy = torch.sqrt(c0_0 * c0_0 + c0_1 * c0_1)
    return torch.stack([torch.atan2(c1_2, c2_2),
                        torch.atan2(-c0_2, sy),
                        torch.atan2(c0_1, c0_0)], dim=-1)


def make_front():
    """Head front half: proj/rot/pose/scale/hand assembly, returning MHR inputs."""

    def front(self, x, init_estimate=None):
        helpers = _helpers(self)
        pred = self.proj(x)
        if init_estimate is not None:
            pred = pred + init_estimate

        count = 6
        global_rot_6d = pred[:, :count]
        global_rot_euler = helpers.rotmat_to_euler_ZYX(helpers.rot6d_to_rotmat(global_rot_6d))
        global_trans = torch.zeros_like(global_rot_euler)

        pred_pose_cont = pred[:, count:count + self.body_cont_dim]
        count += self.body_cont_dim
        euler = helpers.compact_cont_to_model_params_body_fast(pred_pose_cont)
        width = euler.shape[1]
        zeroed = set(int(i) for i in helpers.mhr_param_hand_idxs)
        keep = torch.tensor([0.0 if (i in zeroed or i >= width - 3) else 1.0 for i in range(width)],
                            dtype=euler.dtype, device=euler.device)
        pred_pose_euler = euler * keep

        pred_shape = pred[:, count:count + self.num_shape_comps]
        count += self.num_shape_comps
        pred_scale = pred[:, count:count + self.num_scale_comps]
        count += self.num_scale_comps
        pred_hand = pred[:, count:count + self.num_hand_comps * 2]
        count += self.num_hand_comps * 2
        pred_face = pred[:, count:count + self.num_face_comps] * 0

        if getattr(self, "enable_hand_model", False):
            # Wrist-centric predictions: rotate/translate into the body frame.
            original_rot = global_rot_euler
            original_trans = global_trans
            matrix = helpers.euler_to_rotmat_xyz(original_rot) @ self.local_to_world_wrist
            global_rot_euler = helpers.rotmat_to_euler_xyz(matrix)
            global_trans = -(helpers.euler_to_rotmat_xyz(global_rot_euler) @
                             (self.right_wrist_coords - self.root_coords) + self.root_coords) \
                + original_trans

        scales = self.scale_mean[None, :] + pred_scale @ self.scale_comps
        full_pose = torch.cat([global_trans * 10, global_rot_euler, pred_pose_euler[..., :130]], dim=1)
        full_pose = self.replace_hands_in_pose(full_pose, pred_hand)
        model_params = torch.cat([full_pose, scales], dim=1)
        if getattr(self, "enable_hand_model", False):
            blocked = set(int(i) for i in self.nonhand_param_idxs)
            keep = torch.tensor([0.0 if i in blocked else 1.0
                                 for i in range(model_params.shape[1])],
                                dtype=model_params.dtype, device=model_params.device)
            model_params = model_params * keep
        return pred_shape, model_params, pred_face

    return front


def make_hand_cont_converter(utils):
    """Mutation-free `compact_cont_to_model_params_hand_fast` (permutation, no scatter)."""

    def convert(hand_cont):
        idx = utils._get_cached_idx(hand_cont.device)
        threedofs = torch.index_select(hand_cont, -1, idx["cont_3dof"]).unflatten(-1, (-1, 6))
        params_3dofs = utils._batchXYZfrom6D_jit(threedofs).flatten(-2, -1)
        onedofs = torch.index_select(hand_cont, -1, idx["cont_1dof"]).unflatten(-1, (-1, 2))
        params_1dofs = torch.atan2(onedofs[..., 0], onedofs[..., 1])
        flat = torch.cat([params_3dofs, params_1dofs], dim=-1)
        if convert.permutation is None:
            order = torch.cat([idx["param_3dof"], idx["param_1dof"]]).long().cpu()
            if order.numel() != 27:
                raise RuntimeError("hand parameter conversion is not a pure permutation")
            inverse = torch.empty(27, dtype=torch.long)
            inverse[order] = torch.arange(27, dtype=torch.long)
            convert.permutation = inverse
        return flat[..., convert.permutation.to(flat.device)]

    convert.permutation = None
    return convert


def euler_to_rotmat_xyz(euler):
    """Functional replacement for `euler_to_rotmat_xyz` (no empty + element writes)."""
    x, y, z = euler[..., 0], euler[..., 1], euler[..., 2]
    cx, sx = torch.cos(x), torch.sin(x)
    cy, sy = torch.cos(y), torch.sin(y)
    cz, sz = torch.cos(z), torch.sin(z)
    return torch.stack([
        torch.stack([cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz], dim=-1),
        torch.stack([cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx], dim=-1),
        torch.stack([-sy, cy * sx, cx * cy], dim=-1),
    ], dim=-2)


def install(model):
    """Patch every pose head to use the mutation-free core."""
    core = make_core()
    replace = make_replace_hands()
    patched = []
    for name in ("head_pose", "head_pose_hand"):
        head = getattr(model, name, None)
        if head is None or not hasattr(head, "_head_forward_core"):
            continue
        head._head_forward_core = types.MethodType(core, head)
        head._head_forward_core_slim = types.MethodType(make_slim_core(), head)
        head.replace_hands_in_pose = types.MethodType(replace, head)
        # The helper mutates a preallocated buffer, which the ONNX exporter cannot follow.
        _helpers(head).rotmat_to_euler_ZYX = rotmat_to_euler_zyx
        # Its helpers call F.normalize, whose exported form leaves dangling inputs.
        utils = next((module for name, module in sys.modules.items()
                      if name.endswith("mhr_utils")), None)
        if utils is not None and not getattr(utils, "_rgb_normalize_patched", False):
            utils.F.normalize = safe_normalize
            utils._rgb_normalize_patched = True
        if utils is not None and not getattr(utils, "_rgb_convert_patched", False):
            converted = make_body_cont_converter(utils)
            _helpers(head).compact_cont_to_model_params_body_fast = converted
            utils.compact_cont_to_model_params_body_fast = converted
            utils._batchXYZfrom6D_jit = batch_xyz_from_6d
            _helpers(head).compact_cont_to_model_params_hand_fast = make_hand_cont_converter(utils)
            _helpers(head).euler_to_rotmat_xyz = euler_to_rotmat_xyz
            utils.euler_to_rotmat_xyz = euler_to_rotmat_xyz
            utils._rgb_convert_patched = True
        patched.append(name)
    return patched
