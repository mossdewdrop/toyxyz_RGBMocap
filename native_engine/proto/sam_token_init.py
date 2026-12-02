"""Exportable SAM decoder token initialisation.

Reproduces the `forward_decoder` preamble: pose token, previous estimate,
prompt embeddings, hand-detect and keypoint token blocks, plus the image
augment / ray-conditioned features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TokenInit(nn.Module):
    def __init__(self, model, hand: bool = False):
        super().__init__()
        suffix = "_hand" if hand else ""
        self.hand = hand
        self.init_to_token = getattr(model, "init_to_token_mhr" + suffix)
        self.prev_to_token = getattr(model, "prev_to_token_mhr" + suffix)
        self.prompt_encoder = model.prompt_encoder
        self.prompt_to_token = model.prompt_to_token
        self.ray_cond_emb = getattr(model, "ray_cond_emb" + suffix)
        self.hand_pe_layer = getattr(model, "hand_pe_layer", None) if hand else None
        pose_weight = getattr(model, "init_pose_hand" if hand else "init_pose").weight
        self.init_pose = pose_weight.detach().clone()
        camera = getattr(model, "init_camera_hand" if hand else "init_camera", None)
        self.init_camera = camera.weight.detach().clone() if camera is not None else None
        self.hand_box = (model.hand_box_embedding.weight.detach().clone()
                         if hasattr(model, "hand_box_embedding") else None)
        self.keypoint = getattr(model, "keypoint_embedding" + suffix).weight.detach().clone()
        keypoint3d = getattr(model, "keypoint3d_embedding" + suffix, None)
        self.keypoint3d = keypoint3d.weight.detach().clone() if keypoint3d is not None else None
        self.has_keypoint3d = self.keypoint3d is not None

    def forward(self, image_embeddings, ray_cond, keypoints, init_estimate, condition_info,
                prev_estimate):
        batch = image_embeddings.shape[0]
        pose = self.init_pose.expand(batch, -1).unsqueeze(1)
        if self.init_camera is not None:
            pose = torch.cat([pose, self.init_camera.expand(batch, -1).unsqueeze(1)], dim=-1)

        if init_estimate is None:
            init_estimate = pose
        if prev_estimate is None:
            prev_estimate = init_estimate
        init_input = torch.cat([condition_info.view(batch, 1, -1), init_estimate], dim=-1)
        tokens = self.init_to_token(init_input).view(batch, 1, -1)

        prev_embeddings = self.prev_to_token(prev_estimate).view(batch, 1, -1)
        if self.hand and self.hand_pe_layer is not None:
            image_augment = self.hand_pe_layer(image_embeddings.shape[-2:]).unsqueeze(0)
        else:
            image_augment = self.prompt_encoder.get_dense_pe(image_embeddings.shape[-2:])
        image_embeddings = self.ray_cond_emb(image_embeddings, ray_cond)
        prompt_embeddings, _mask = self.prompt_encoder(keypoints=keypoints)
        prompt_embeddings = self.prompt_to_token(prompt_embeddings)

        tokens = torch.cat([tokens, prev_embeddings, prompt_embeddings], dim=1)
        augment = torch.zeros_like(tokens)
        augment = torch.cat([augment[:, :1], prev_embeddings, prompt_embeddings], dim=1)

        blocks = []
        if self.hand_box is not None:
            blocks.append(self.hand_box.unsqueeze(0).expand(batch, -1, -1))
        blocks.append(self.keypoint.unsqueeze(0).expand(batch, -1, -1))
        if self.has_keypoint3d:
            blocks.append(self.keypoint3d.unsqueeze(0).expand(batch, -1, -1))
        extra = torch.cat(blocks, dim=1)
        tokens = torch.cat([tokens, extra], dim=1)
        augment = torch.cat([augment, torch.zeros_like(extra)], dim=1)

        return tokens, augment, image_embeddings, pose
