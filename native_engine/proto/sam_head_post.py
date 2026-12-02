"""Exportable head tail (keypoints from MHR output) and camera projection."""
from __future__ import annotations

import torch
import torch.nn as nn


class HeadTail(nn.Module):
    """MHR (verts, skeleton state) -> 70 keypoints, matching _mhr_forward_core."""

    def __init__(self, head):
        super().__init__()
        self.mapping = head.keypoint_mapping.detach().clone()
        self.hand_model = bool(getattr(head, "enable_hand_model", False))

    def forward(self, verts, skel):
        joint_coords = skel[:, :, 0:3] * 0.01
        verts = verts * 0.01
        joints = torch.cat([verts, joint_coords], dim=1)
        keypoints = torch.einsum("kv,bvc->bkc", self.mapping, joints)
        if self.hand_model:
            # The hand head keeps only the wrist-centric joint range.
            width = keypoints.shape[1]
            keep = torch.tensor([0.0 if (i < 21 or i >= 42) else 1.0 for i in range(width)],
                                dtype=keypoints.dtype, device=keypoints.device)
            keypoints = keypoints * keep[None, :, None]
        sign = torch.tensor([1.0, -1.0, -1.0], dtype=keypoints.dtype, device=keypoints.device)
        return keypoints[:, :70] * sign


class CameraProject(nn.Module):
    """PerspectiveHead.proj + perspective_projection + crop-space transform."""

    def __init__(self, camera_head, model):
        super().__init__()
        self.proj = camera_head.proj
        self.default_scale_factor = camera_head.default_scale_factor
        self.use_intrin_center = bool(model.cfg.MODEL.DECODER.get("USE_INTRIN_CENTER", False))

    def forward(self, pose_token, prev_camera, points_3d, bbox_center, bbox_size,
                ori_img_size, cam_int, affine_trans, img_size):
        pred_cam = self.proj(pose_token)
        if prev_camera is not None:
            pred_cam = pred_cam + prev_camera

        s = -pred_cam[:, 0]
        tx = pred_cam[:, 1]
        ty = -pred_cam[:, 2]

        bs = bbox_size * s * self.default_scale_factor + 1e-8
        focal_length = cam_int[:, 0, 0]
        tz = 2 * focal_length / bs

        if self.use_intrin_center:
            cx = 2 * (bbox_center[:, 0] - cam_int[:, 0, 2]) / bs
            cy = 2 * (bbox_center[:, 1] - cam_int[:, 1, 2]) / bs
        else:
            cx = 2 * (bbox_center[:, 0] - ori_img_size[:, 0] / 2) / bs
            cy = 2 * (bbox_center[:, 1] - ori_img_size[:, 1] / 2) / bs

        pred_cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        j3d_cam = points_3d + pred_cam_t[:, None]

        projected = torch.einsum("bij,bpj->bpi", cam_int, j3d_cam)
        kps2d = projected[..., :2] / j3d_cam[..., 2:3]

        homogeneous = torch.cat([kps2d, torch.ones_like(kps2d[..., :1])], dim=-1)
        cropped = torch.einsum("bpj,bkj->bpk", homogeneous, affine_trans)
        cropped = cropped[..., :2] / img_size[:, None, :] - 0.5

        return pred_cam_t, kps2d, j3d_cam[..., 2], cropped
