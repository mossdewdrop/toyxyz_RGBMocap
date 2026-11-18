"""Re-export every hand-branch graph with a dynamic batch axis (two hands)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
OUT = ROOT / "native_engine" / "onnx" / "sam"
DYNAMIC = {}


def add_dynamic(names):
    for name in names:
        DYNAMIC[name] = {0: "b"}


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
    from mocap.flow_sam import build_extractor
    import sam_head_post
    import sam_kp_update
    import sam_token_init

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model
    report = []
    generator = torch.Generator().manual_seed(0)

    def export(module, args, names, outputs, target, dynamic_axes):
        path = OUT / target
        torch.onnx.export(module, args, str(path), opset_version=17, input_names=names,
                          output_names=outputs, do_constant_folding=True, dynamo=False,
                          dynamic_axes=dynamic_axes)
        graph = onnx.load(str(path), load_external_data=False).graph
        empty = len([n for n in graph.node if any(x == "" for x in n.input)])
        report.append("%s nodes=%d empty=%d" % (target, len(graph.node), empty))

    # decoder layers + norm
    decoder = model.decoder_hand
    decoder.train(False)
    token = torch.randn(2, 145, 1024, generator=generator)
    image = torch.randn(2, 1024, 1280, generator=generator)
    augment = torch.randn(2, 145, 1024, generator=generator)
    image_augment = torch.randn(1, 1024, 1280, generator=generator)

    class LayerWrap(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, token_in, image_in, token_aug, image_aug):
            out = self.module(token_in, image_in, token_aug, image_aug, None)
            return out[0] if isinstance(out, (tuple, list)) else out

    axes = {"token": {0: "b"}, "image": {0: "b"}, "token_augment": {0: "b"},
            "image_augment": {0: "b"}, "token_out": {0: "b"}}
    for index, layer in enumerate(decoder.layers):
        export(LayerWrap(layer.eval()), (token, image, augment, image_augment),
               ["token", "image", "token_augment", "image_augment"], ["token_out"],
               f"hand_decoder_layer{index}.onnx", axes)

    class NormWrap(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm

        def forward(self, token_in):
            return self.norm(token_in)

    export(NormWrap(decoder.norm_final.eval()), (token,), ["token"], ["token_out"],
           "hand_decoder_norm.onnx", {"token": {0: "b"}, "token_out": {0: "b"}})

    # head front / tail
    import types
    head = model.head_pose_hand
    head._front = types.MethodType(__import__("mhr_head_torch").make_front(), head)

    class FrontWrap(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def forward(self, token_in, init):
            return self.owner._front(token_in, init)

    pose = torch.randn(2, 1024, generator=generator)
    init = model.init_pose_hand.weight.detach().expand(2, -1).contiguous()
    # Dynamic batch reintroduces dangling shape inputs here, so this graph is
    # exported at the fixed batch of two hands.
    export(FrontWrap(head), (pose, init), ["token", "init"],
           ["identity", "model_params", "expr"], "hand_head_front.onnx", None)

    tail = sam_head_post.HeadTail(head)
    verts = torch.randn(2, 18439, 3, generator=generator)
    skel = torch.randn(2, 127, 8, generator=generator)
    export(tail, (verts, skel), ["verts", "skel"], ["keypoints"], "hand_head_tail.onnx",
           {"verts": {0: "b"}, "skel": {0: "b"}, "keypoints": {0: "b"}})

    # camera projection
    camera = sam_head_post.CameraProject(model.head_camera_hand, model)
    cam_args = (pose, model.init_camera_hand.weight.detach().expand(2, -1).contiguous(),
                torch.randn(2, 70, 3, generator=generator),
                torch.randn(2, 2, generator=generator), torch.rand(2, generator=generator) + 1,
                torch.randn(2, 2, generator=generator), torch.eye(3)[None].expand(2, -1, -1).contiguous(),
                torch.zeros(2, 2, 3), torch.ones(2, 2))
    cam_names = ["pose_token", "prev_camera", "points_3d", "bbox_center", "bbox_size",
                 "img_size", "cam_int", "affine_trans", "crop_size"]
    export(camera, cam_args, cam_names, ["cam_t", "kps2d", "depth", "kps2d_cropped"],
           "hand_camera_project.onnx", {name: {0: "b"} for name in cam_names})

    # keypoint update
    update = sam_kp_update.KeypointTokenUpdate(model, 5, 75, hand=True)
    up_args = (token, augment, torch.randn(2, 1280, 32, 32, generator=generator),
               torch.rand(2, 70, 2, generator=generator) - 0.5,
               torch.rand(2, 70, generator=generator) + 0.1,
               torch.randn(2, 70, 3, generator=generator))
    up_names = ["tokens", "augment", "image_feature", "kps2d_cropped", "kps2d_depth", "kps3d"]
    export(update, up_args, up_names, ["tokens_out", "augment_out"], "hand_keypoint_update.onnx",
           {name: {0: "b"} for name in up_names})

    # token init
    import sam_3d_body.models.modules.camera_embed as camera_embed
    original_interpolate = camera_embed.F.interpolate

    def no_antialias(*args, **kwargs):
        kwargs["antialias"] = False
        return original_interpolate(*args, **kwargs)

    init_module = sam_token_init.TokenInit(model, hand=True)

    class InitWrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, image_embeddings, ray_cond, keypoints, condition_info):
            return self.inner(image_embeddings, ray_cond, keypoints, None, condition_info, None)

    init_args = (torch.randn(2, 1280, 32, 32, generator=generator),
                 torch.randn(2, 2, 512, 512, generator=generator),
                 torch.zeros(2, 1, 3), torch.randn(2, 3, generator=generator))
    init_names = ["image_embeddings", "ray_cond", "keypoints", "condition_info"]
    camera_embed.F.interpolate = no_antialias
    export(InitWrap(init_module), init_args, init_names,
           ["tokens", "augment", "image_features", "pose"], "hand_token_init.onnx",
           {name: {0: "b"} for name in init_names})
    camera_embed.F.interpolate = original_interpolate

    print("\n".join(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
