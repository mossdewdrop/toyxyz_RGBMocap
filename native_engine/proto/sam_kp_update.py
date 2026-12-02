"""Functional, exportable keypoint-token update for the SAM decoder loop.

Mirrors `keypoint_token_update_fn` + `keypoint3d_token_update_fn` without any
in-place slice assignment: the token sequences are rebuilt by concatenation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class KeypointTokenUpdate(nn.Module):
    def __init__(self, model, kps_start: int, kps3d_start: int, hand: bool = False):
        super().__init__()
        suffix = "_hand" if hand else ""
        self.posemb = getattr(model, "keypoint_posemb_linear" + suffix)
        self.feat_linear = getattr(model, "keypoint_feat_linear" + suffix)
        self.posemb3d = getattr(model, "keypoint3d_posemb_linear" + suffix)
        self.kps_start = kps_start
        self.kps3d_start = kps3d_start
        self.num_kps = int(getattr(model, "keypoint_embedding" + suffix).weight.shape[0])
        self.num_kps3d = int(getattr(model, "keypoint3d_embedding" + suffix).weight.shape[0])
        self.pelvis = [int(model.pelvis_idx[0]), int(model.pelvis_idx[1])]
        self.idx2 = torch.tensor([int(i) for i in getattr(model, "keypoint_embedding_idxs" + suffix)],
                                 dtype=torch.long)
        self.idx3 = torch.tensor([int(i) for i in getattr(model, "keypoint3d_embedding_idxs" + suffix)],
                                 dtype=torch.long)

    def forward(self, tokens, augment, image_feature, kps2d_cropped, kps2d_depth, kps3d):
        idx2 = self.idx2.to(kps2d_cropped.device)
        sub = kps2d_cropped.index_select(1, idx2)
        depth = kps2d_depth.index_select(1, idx2)

        invalid = ((sub[..., 0] + 0.5 < 0) | (sub[..., 0] + 0.5 > 1) |
                   (sub[..., 1] + 0.5 < 0) | (sub[..., 1] + 0.5 > 1) |
                   (depth < 1e-5))
        keep = (~invalid).to(sub.dtype).unsqueeze(-1)

        embed = self.posemb(sub) * keep

        points = (sub * 2)[:, :, None, :]
        sampled = F.grid_sample(image_feature, points, mode="bilinear", padding_mode="zeros",
                                align_corners=False).squeeze(3).permute(0, 2, 1)
        sampled = sampled * keep
        feature_add = self.feat_linear(sampled)

        start, count = self.kps_start, self.num_kps
        tokens = torch.cat([tokens[:, :start], tokens[:, start:start + count] + feature_add,
                            tokens[:, start + count:]], dim=1)
        augment = torch.cat([augment[:, :start], embed, augment[:, start + count:]], dim=1)

        centre = (kps3d[:, [self.pelvis[0]], :] + kps3d[:, [self.pelvis[1]], :]) / 2
        normalised = (kps3d - centre).index_select(1, self.idx3.to(kps3d.device))
        embed3d = self.posemb3d(normalised)
        start3, count3 = self.kps3d_start, self.num_kps3d
        augment = torch.cat([augment[:, :start3], embed3d, augment[:, start3 + count3:]], dim=1)
        return tokens, augment
