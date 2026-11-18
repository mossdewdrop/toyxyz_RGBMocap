"""Export the hand token-init pieces separately so the driver assembles the sequence.

The traced concatenation of five blocks produced inconsistent widths, so each
piece is exported alone (fixed width) and the driver does explicit numpy concat.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "onnx" / "sam"
DATA = ROOT / "native_engine" / "data" / "sam_hand"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnx
    import torch

    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
    from mocap.flow_sam import build_extractor

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model
    import sam_3d_body.models.modules.camera_embed as camera_embed

    DATA.mkdir(parents=True, exist_ok=True)
    report = []
    generator = torch.Generator().manual_seed(0)

    # 1. three 1-token pieces
    class Pieces(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.init_to_token = owner.init_to_token_mhr_hand
            self.prev_to_token = owner.prev_to_token_mhr_hand
            self.prompt_encoder = owner.prompt_encoder
            self.prompt_to_token = owner.prompt_to_token

        def forward(self, init_input, prev_estimate, keypoints):
            first = self.init_to_token(init_input).view(init_input.shape[0], 1, -1)
            second = self.prev_to_token(prev_estimate).view(prev_estimate.shape[0], 1, -1)
            prompt, _mask = self.prompt_encoder(keypoints=keypoints)
            third = self.prompt_to_token(prompt)
            return first, second, third

    pieces = Pieces(model).eval()
    init_input = torch.randn(2, 1, 525, generator=generator)
    prev_estimate = torch.randn(2, 1, 522, generator=generator)
    keypoints = torch.zeros(2, 1, 3)
    with torch.no_grad():
        expected = pieces(init_input, prev_estimate, keypoints)
    print("pieces widths:", [tuple(x.shape) for x in expected], flush=True)

    target = OUT / "hand_token_pieces.onnx"
    torch.onnx.export(pieces, (init_input, prev_estimate, keypoints), str(target),
                      opset_version=17,
                      input_names=["init_input", "prev_estimate", "keypoints"],
                      output_names=["init_token", "prev_token", "prompt_token"],
                      do_constant_folding=True, dynamo=False,
                      dynamic_axes={"init_input": {0: "b"}, "prev_estimate": {0: "b"},
                                    "keypoints": {0: "b"}, "init_token": {0: "b"},
                                    "prev_token": {0: "b"}, "prompt_token": {0: "b"}})
    graph = onnx.load(str(target), load_external_data=False).graph
    report.append("%s nodes=%d empty=%d" % (
        target.name, len(graph.node),
        len([n for n in graph.node if any(x == "" for x in n.input)])))

    # 2. ray-conditioned image features
    class ImageCond(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, image_embeddings, ray_cond):
            return self.encoder(image_embeddings, ray_cond)

    cond = ImageCond(model.ray_cond_emb_hand).eval()
    image = torch.randn(2, 1280, 32, 32, generator=generator)
    rays = torch.randn(2, 2, 512, 512, generator=generator)
    original = camera_embed.F.interpolate

    def no_antialias(*args, **kwargs):
        kwargs["antialias"] = False
        return original(*args, **kwargs)

    camera_embed.F.interpolate = no_antialias
    with torch.no_grad():
        reference = cond(image, rays)
    target_cond = OUT / "hand_image_cond.onnx"
    torch.onnx.export(cond, (image, rays), str(target_cond), opset_version=17,
                      input_names=["image_embeddings", "ray_cond"],
                      output_names=["image_features"], do_constant_folding=True, dynamo=False,
                      dynamic_axes={"image_embeddings": {0: "b"}, "ray_cond": {0: "b"},
                                    "image_features": {0: "b"}})
    graph = onnx.load(str(target_cond), load_external_data=False).graph
    report.append("%s nodes=%d empty=%d" % (
        target_cond.name, len(graph.node),
        len([n for n in graph.node if any(x == "" for x in n.input)])))
    camera_embed.F.interpolate = original

    # 3. constant blocks
    with torch.no_grad():
        dense_pe = model.hand_pe_layer((32, 32)).unsqueeze(0)
        # The initial keypoint prompt is fixed, so its embedding is a constant.
        initial = torch.tensor([[[0.0, 0.0, -2.0]]])
        prompt_raw, _mask = model.prompt_encoder(keypoints=initial)
        prompt_token = model.prompt_to_token(prompt_raw)
    print("prompt constant", tuple(prompt_token.shape), flush=True)
    np.savez_compressed(
        DATA / "hand_blocks.npz",
        hand_box=model.hand_box_embedding.weight.detach().cpu().numpy(),
        keypoint=model.keypoint_embedding_hand.weight.detach().cpu().numpy(),
        keypoint3d=model.keypoint3d_embedding_hand.weight.detach().cpu().numpy(),
        prompt_token=prompt_token.detach().cpu().numpy(),
        image_augment=dense_pe.detach().cpu().numpy())
    report.append("blocks hand_box=%s keypoint=%s keypoint3d=%s image_augment=%s" % (
        tuple(model.hand_box_embedding.weight.shape),
        tuple(model.keypoint_embedding_hand.weight.shape),
        tuple(model.keypoint3d_embedding_hand.weight.shape), tuple(dense_pe.shape)))
    print("\n".join(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
