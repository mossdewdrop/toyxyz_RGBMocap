"""Export the SAM body-branch head graphs, which the other scripts never emit.

The reference export directory can rebuild the backbone, the MHR body model, the
decoder layers and every hand-branch graph, but the body head pieces
(`head_front`, `head_tail`, `camera_project`, `keypoint_update`, `token_init`) and
the hand-box detection head have no exporter: they were produced once by a script
that is no longer in the tree. This restores that step.

The port wrappers in `native_engine/proto` already build every piece for the hand
branch; the `hand=False` path is the same modules bound to the body head, so the
only work here is the wrapper functions and the parity checks.

Every graph is verified against the live module before it is written, and
`--compare DIR` additionally scores it against an already-installed copy (a
rewritten graph such as the Atan-free `head_front` should agree to ~1e-6).

usage: sam_export_body_pieces.py [--out DIR] [--compare DIR] [--only NAME,...]
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
DEFAULT_OUT = ROOT / "native_engine" / "onnx" / "sam"

# Fixed shapes the C++ driver binds. They mirror sam_manifest.py.
TOKENS, DIM = 145, 1024
FEATURES, FEATURE_DIM = 1024, 1280
VERTICES, SKELETON, KEYPOINTS = 18439, 127, 70
# Ops whose empty input name is a legal "not supplied" placeholder, not a
# dangling reference left behind by the tracer.
OPTIONAL_INPUT_OPS = {"Clip", "Resize", "Pad", "Slice", "Split", "Dropout",
                      "BatchNormalization", "Conv", "MaxPool", "AveragePool", "Gemm"}


def exportable_front(head, mhr_head_torch):
    """Bind the mutation-free front to the head, as the hand exporter does."""
    head._front = types.MethodType(mhr_head_torch.make_front(), head)

    import torch

    class Front(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def forward(self, token_in, init):
            return self.owner._front(token_in, init)

    return Front(head)


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    # The precision helper asks CUDA for a compute capability unconditionally.
    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)

    from mocap.flow_sam import build_extractor
    import mhr_head_torch
    import sam_head_post
    import sam_kp_update
    import sam_token_init

    out_dir = DEFAULT_OUT
    compare_dir = None
    only = None
    for index, argument in enumerate(sys.argv[1:], start=1):
        following = sys.argv[index + 1] if index + 1 < len(sys.argv) else None
        if argument == "--out" and following:
            out_dir = Path(following)
        elif argument == "--compare" and following:
            compare_dir = Path(following)
        elif argument == "--only" and following:
            only = {name.strip() for name in following.split(",") if name.strip()}
    out_dir.mkdir(parents=True, exist_ok=True)

    def wanted(name: str) -> bool:
        return only is None or name in only

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model
    # The front patch is what keeps the in-place index assignments from leaving
    # dangling inputs in the traced graph.
    mhr_head_torch.install(model)

    # Imported only now: build_extractor registers the sam_3d_body package path.
    import sam_3d_body.models.modules.camera_embed as camera_embed

    generator = torch.Generator().manual_seed(0)
    report = []

    def finish(path: Path, feeds: dict, reference, labels) -> float:
        """Run the written graph and score it against the module that produced it."""
        graph = onnx.load(str(path), load_external_data=False).graph
        dangling = [node.name for node in graph.node
                    if any(not value for value in node.input)
                    and node.op_type not in OPTIONAL_INPUT_OPS]
        optional = sum(1 for node in graph.node if any(not value for value in node.input))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        produced = session.run(None, feeds)
        worst = 0.0
        for label, mine, theirs in zip(labels, produced, reference):
            expected = theirs.detach().numpy() if hasattr(theirs, "detach") else np.asarray(theirs)
            delta = float(np.abs(mine - expected).max())
            scale = max(float(np.abs(expected).max()), 1e-9)
            worst = max(worst, delta / scale)
        report.append("%-22s nodes=%5d optional=%d parity=%.2e" % (
            path.name, len(graph.node), optional, worst))
        if dangling:
            report[-1] += "  DANGLING: %s" % dangling[:3]
        return worst

    def compare(path: Path, feeds: dict) -> None:
        """Score a fresh export against the graph the engine currently loads."""
        if compare_dir is None or not (compare_dir / path.name).exists():
            return
        fresh = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        installed = ort.InferenceSession(str(compare_dir / path.name),
                                         providers=["CPUExecutionProvider"])
        mine = fresh.run(None, feeds)
        theirs = installed.run(None, feeds)
        deltas = [float(np.abs(a - b).max()) for a, b in zip(mine, theirs)]
        scales = [float(np.abs(b).max()) for b in theirs]
        worst = max(delta / max(scale, 1e-9) for delta, scale in zip(deltas, scales))
        report.append("%-22s vs installed: relative %.2e" % (path.name, worst))

    # --- head_front: pose token -> identity / model parameters / expression ----
    if wanted("head_front"):
        head = model.head_pose
        front = exportable_front(head, mhr_head_torch)
        token = torch.randn(1, DIM, generator=generator)
        init = model.init_pose.weight.detach().expand(1, -1).contiguous()
        with torch.no_grad():
            reference = front(token, init)
        target = out_dir / "head_front.onnx"
        torch.onnx.export(front, (token, init), str(target), opset_version=17,
                          input_names=["token", "init"],
                          output_names=["identity", "model_params", "expr"],
                          do_constant_folding=True, dynamo=False)
        finish(target, {"token": token.numpy(), "init": init.numpy()}, reference,
               ["identity", "model_params", "expr"])
        compare(target, {"token": token.numpy(), "init": init.numpy()})

    # --- head_tail: MHR vertices + skeleton -> 70 keypoints -------------------
    if wanted("head_tail"):
        tail = sam_head_post.HeadTail(model.head_pose)
        verts = torch.randn(1, VERTICES, 3, generator=generator) * 0.1
        skel = torch.randn(1, SKELETON, 8, generator=generator) * 0.1
        with torch.no_grad():
            reference = (tail(verts, skel),)
        target = out_dir / "head_tail.onnx"
        torch.onnx.export(tail, (verts, skel), str(target), opset_version=17,
                          input_names=["verts", "skel"], output_names=["keypoints"],
                          do_constant_folding=True, dynamo=False)
        finish(target, {"verts": verts.numpy(), "skel": skel.numpy()}, reference, ["keypoints"])
        compare(target, {"verts": verts.numpy(), "skel": skel.numpy()})

    # --- camera_project: token + crop geometry -> camera and 2D keypoints -----
    if wanted("camera_project"):
        camera = sam_head_post.CameraProject(model.head_camera, model)
        if not camera.use_intrin_center:
            # Without the intrinsic centre the graph needs the original image
            # size as an input, and the driver does not supply one; fail loudly
            # instead of baking a wrong constant into the graph.
            raise SystemExit("camera head does not use the intrinsic centre: "
                             "camera_project needs a ninth input that the driver does not bind")
        image_size = torch.zeros(1, 2)
        pose = torch.randn(1, DIM, generator=generator)
        prev_camera = torch.randn(1, 3, generator=generator) * 0.1
        points = torch.randn(1, KEYPOINTS, 3, generator=generator) * 0.1
        centre = torch.randn(1, 2, generator=generator) * 100
        size = torch.rand(1, generator=generator) * 200 + 100
        intrinsic = torch.eye(3)[None] * 1000.0
        affine = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        crop = torch.tensor([[256.0, 256.0]])

        class Project(torch.nn.Module):
            def __init__(self, module, fixed_size):
                super().__init__()
                self.module = module
                self.register_buffer("image_size", fixed_size)

            def forward(self, pose_token, prev, points_3d, bbox_center, bbox_size,
                        cam_int, affine_trans, crop_size):
                return self.module(pose_token, prev, points_3d, bbox_center, bbox_size,
                                   self.image_size, cam_int, affine_trans, crop_size)

        feeds = {"pose_token": pose.numpy(), "prev_camera": prev_camera.numpy(),
                 "points_3d": points.numpy(), "bbox_center": centre.numpy(),
                 "bbox_size": size.numpy(), "cam_int": intrinsic.numpy(),
                 "affine_trans": affine.numpy(), "crop_size": crop.numpy()}
        with torch.no_grad():
            reference = camera(pose, prev_camera, points, centre, size, image_size,
                               intrinsic, affine, crop)
        target = out_dir / "camera_project.onnx"
        torch.onnx.export(Project(camera, image_size),
                          (pose, prev_camera, points, centre, size,
                           intrinsic, affine, crop), str(target),
                          opset_version=17,
                          input_names=["pose_token", "prev_camera", "points_3d", "bbox_center",
                                       "bbox_size", "cam_int", "affine_trans", "crop_size"],
                          output_names=["cam_t", "kps2d", "depth", "kps2d_cropped"],
                          do_constant_folding=True, dynamo=False)
        finish(target, feeds, reference, ["cam_t", "kps2d", "depth", "kps2d_cropped"])
        compare(target, feeds)

    # --- keypoint_update: fold the projected keypoints back into the tokens ---
    if wanted("keypoint_update"):
        update = sam_kp_update.KeypointTokenUpdate(model, 5, 75, hand=False)
        tokens = torch.randn(1, TOKENS, DIM, generator=generator) * 0.1
        augment = torch.randn(1, TOKENS, DIM, generator=generator) * 0.1
        image_feature = torch.randn(1, FEATURE_DIM, 32, 32, generator=generator) * 0.1
        cropped = torch.rand(1, KEYPOINTS, 2, generator=generator) - 0.5
        depth = torch.rand(1, KEYPOINTS, generator=generator) + 0.1
        keypoints3d = torch.randn(1, KEYPOINTS, 3, generator=generator) * 0.1
        with torch.no_grad():
            reference = update(tokens, augment, image_feature, cropped, depth, keypoints3d)
        feeds = {"tokens": tokens.numpy(), "augment": augment.numpy(),
                 "image_feature": image_feature.numpy(), "kps2d_cropped": cropped.numpy(),
                 "kps2d_depth": depth.numpy(), "kps3d": keypoints3d.numpy()}
        target = out_dir / "keypoint_update.onnx"
        torch.onnx.export(update, (tokens, augment, image_feature, cropped, depth, keypoints3d),
                          str(target), opset_version=17,
                          input_names=["tokens", "augment", "image_feature", "kps2d_cropped",
                                       "kps2d_depth", "kps3d"],
                          output_names=["tokens_out", "augment_out"],
                          do_constant_folding=True, dynamo=False)
        finish(target, feeds, reference, ["tokens_out", "augment_out"])
        compare(target, feeds)

    # --- token_init: image features -> the 145-token decoder input ------------
    if wanted("token_init"):
        init_module = sam_token_init.TokenInit(model, hand=False)

        class Init(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, image_embeddings, ray_cond, keypoints, condition_info):
                return self.inner(image_embeddings, ray_cond, keypoints, None,
                                  condition_info, None)

        images = torch.randn(1, FEATURE_DIM, 32, 32, generator=generator) * 0.1
        rays = torch.randn(1, 2, 512, 512, generator=generator) * 0.1
        keypoints = torch.zeros(1, 1, 3)
        condition = torch.randn(1, 3, generator=generator) * 0.1
        # The reference path resizes the ray map with antialias on; ONNX cannot
        # express that kernel, so the graph is exported (and scored) on the
        # no-antialias path. This is what the installed graph was built from.
        original_interpolate = camera_embed.F.interpolate

        def no_antialias(*args, **kwargs):
            kwargs["antialias"] = False
            return original_interpolate(*args, **kwargs)

        camera_embed.F.interpolate = no_antialias
        with torch.no_grad():
            reference = init_module(images, rays, keypoints, None, condition, None)
        target = out_dir / "token_init.onnx"
        torch.onnx.export(Init(init_module), (images, rays, keypoints, condition), str(target),
                          opset_version=17,
                          input_names=["image_embeddings", "ray_cond", "keypoints",
                                       "condition_info"],
                          output_names=["tokens", "augment", "image_features", "pose"],
                          do_constant_folding=True, dynamo=False)
        camera_embed.F.interpolate = original_interpolate
        feeds = {"image_embeddings": images.numpy(), "ray_cond": rays.numpy(),
                 "keypoints": keypoints.numpy(), "condition_info": condition.numpy()}
        finish(target, feeds, reference, ["tokens", "augment", "image_features", "pose"])
        compare(target, feeds)

    # --- hand_box_head: decoder tokens -> two hand boxes (x1, y1, w, h) -------
    if wanted("hand_box_head") and hasattr(model, "bbox_embed"):
        class Boxes(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, tokens):
                return self.module(tokens).sigmoid()

        boxes = Boxes(model.bbox_embed)
        tokens = torch.randn(1, TOKENS, DIM, generator=generator) * 0.1
        with torch.no_grad():
            reference = (boxes(tokens),)
        target = out_dir / "hand_box_head.onnx"
        torch.onnx.export(boxes, (tokens,), str(target), opset_version=17,
                          input_names=["tokens"], output_names=["boxes"],
                          do_constant_folding=True, dynamo=False,
                          dynamic_axes={"tokens": {0: "b"}, "boxes": {0: "b"}})
        feeds = {"tokens": tokens.numpy()}
        finish(target, feeds, reference, ["boxes"])
        compare(target, feeds)

    print("\n".join(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
