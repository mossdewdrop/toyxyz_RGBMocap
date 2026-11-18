"""End-to-end SAM body-branch prototype driven only by the exported ONNX graphs.

Captures the preprocessed inputs from one real frame (via the reference
pipeline), then recomputes the body token with ONNX Runtime only and compares.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
ONNX = ROOT / "native_engine" / "onnx" / "sam"


def capture(extractor, project):
    """Run the reference pipeline and record everything the ONNX path needs."""
    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import extract_tokens

    model = extractor.estimator.model
    state = {}
    original_decoder = model.decoder.forward
    original_camera = model.head_camera.perspective_projection
    original_fd = model.forward_decoder
    original_ray = model.ray_cond_emb.forward

    def decoder_hook(*args, **kwargs):
        if "tokens" not in state:
            state["tokens"] = args[0].detach().clone()
            state["image"] = args[1].detach().clone()
            state["augment"] = args[2].detach().clone()
            state["image_augment"] = args[3].detach().clone()
        return original_decoder(*args, **kwargs)

    def camera_hook(points_3d, pred_cam, bbox_center, bbox_size, img_size, cam_int,
                    use_intrin_center=False):
        result = original_camera(points_3d, pred_cam, bbox_center, bbox_size, img_size, cam_int,
                                 use_intrin_center=use_intrin_center)
        if "bbox_center" not in state and points_3d.shape[1] == 70:
            state["bbox_center"] = bbox_center.detach().clone()
            state["bbox_size"] = bbox_size.detach().clone()
            state["img_size"] = img_size.detach().clone()
            state["cam_int"] = cam_int.detach().clone()
        return result

    def fd_hook(*args, **kwargs):
        if "ray_cond" not in state:
            batch = kwargs.get("batch") or {}
            state["ray_cond"] = batch["ray_cond"].detach().clone()
            state["keypoints"] = kwargs["keypoints"].detach().clone()
            state["condition_info"] = kwargs["condition_info"].detach().clone()
            for key in ("affine_trans", "img_size"):
                if key in batch:
                    reshaped = batch[key].detach().clone().reshape(
                        batch[key].shape[0] * batch[key].shape[1], *batch[key].shape[2:])
                    state[key if key != "img_size" else "img_size_batch"] = reshaped
        return original_fd(*args, **kwargs)

    def ray_hook(image_embeddings, rays):
        if "image_pre" not in state:
            state["image_pre"] = image_embeddings.detach().clone()
        return original_ray(image_embeddings, rays)

    original_update = model.keypoint_token_update_fn

    def update_hook(start, image_embeddings, tokens_in, augment_in, pose_output, layer_idx):
        if "pose0" not in state:
            state["pose0"] = {k: v.detach().clone() for k, v in pose_output.items()
                              if torch.is_tensor(v)}
            state["layer0_tokens"] = tokens_in.detach().clone()
        return original_update(start, image_embeddings, tokens_in, augment_in, pose_output, layer_idx)

    model.decoder.forward = decoder_hook
    model.head_camera.perspective_projection = camera_hook
    model.forward_decoder = fd_hook
    model.ray_cond_emb.forward = ray_hook
    model.keypoint_token_update_fn = update_hook

    tracking = np.load(project / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    stream = cv2.VideoCapture(str(project / "input.mp4"))
    ok, frame = stream.read()
    stream.release()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, _ = extract_tokens(extractor, image, boxes, k, placement=True)

    model.keypoint_token_update_fn = original_update
    model.decoder.forward = original_decoder
    model.head_camera.perspective_projection = original_camera
    model.forward_decoder = original_fd
    model.ray_cond_emb.forward = original_ray
    state["reference_token"] = token.detach().clone()
    return state


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnxruntime as ort
    import torch
    from mocap.flow_sam import build_extractor

    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    state = capture(extractor, PROJECT)
    print("captured:", sorted(state), flush=True)
    model = extractor.estimator.model
    init_pose = model.init_pose.weight.detach().cpu().numpy()
    init_camera = model.init_camera.weight.detach().cpu().numpy()

    def session(name):
        return ort.InferenceSession(str(ONNX / name), providers=["CPUExecutionProvider"])

    def run(name, feed):
        return session(name).run(None, feed)

    np_in = {k: v.detach().cpu().numpy() for k, v in state.items() if torch.is_tensor(v)}

    tokens, augment, image_feat, _pose = run("token_init.onnx", {
        "image_embeddings": np_in["image_pre"],
        "ray_cond": np_in["ray_cond"],
        "keypoints": np_in["keypoints"],
        "condition_info": np_in["condition_info"]})
    ref_tokens = np_in["tokens"]
    ref_augment = np_in["augment"]
    ref_image = np.transpose(np_in["image"].reshape(1, 1280, -1), (0, 2, 1))
    print("init tokens diff %.3e augment %.3e image %.3e" % (
        float(np.abs(tokens - ref_tokens).max()),
        float(np.abs(augment - ref_augment).max()),
        float(np.abs(np.transpose(image_feat.reshape(1, 1280, -1), (0, 2, 1)) - ref_image).max())),
        flush=True)

    image_flat = image_feat.flatten(2).transpose(0, 2, 1) if False else \
        np.transpose(image_feat.reshape(1, 1280, -1), (0, 2, 1))
    augment_flat = augment
    image_augment = state["image_augment"].detach().cpu().numpy()
    image_aug_flat = np.transpose(image_augment.reshape(1, 1280, -1), (0, 2, 1))
    prev_pose = init_pose
    prev_camera = init_camera

    for index in range(6):
        tokens = run(f"decoder_layer{index}.onnx", {
            "token": tokens, "image": image_flat,
            "token_augment": augment_flat, "image_augment": image_aug_flat})[0]
        pose_token = run("decoder_norm.onnx", {"token": tokens})[0][:, 0]
        identity, model_params, expr = run("head_front.onnx",
                                          {"token": pose_token, "init": prev_pose})
        verts, skel = run("mhr_plain.onnx",
                          {"identity": identity, "params": model_params, "expr": expr})
        j3d = run("head_tail.onnx", {"verts": verts, "skel": skel})[0]
        if index < 5:
            cam_t, kps2d, depth, cropped = run("camera_project.onnx", {
                "pose_token": pose_token, "prev_camera": prev_camera, "points_3d": j3d,
                "bbox_center": np_in["bbox_center"], "bbox_size": np_in["bbox_size"],
                "cam_int": np_in["cam_int"],
                "affine_trans": np_in["affine_trans"],
                "crop_size": np_in["img_size_batch"]})
            tokens, augment_flat = run("keypoint_update.onnx", {
                "tokens": tokens, "augment": augment_flat, "image_feature": image_feat,
                "kps2d_cropped": cropped, "kps2d_depth": depth, "kps3d": j3d})
        if index == 0 and "pose0" in state:
            ref_pose_token = run("decoder_norm.onnx",
                                 {"token": state["layer0_tokens"].detach().cpu().numpy()})[0][:, 0]
            ident2, params2, expr2 = run("head_front.onnx",
                                         {"token": ref_pose_token, "init": prev_pose})
            v2, s2 = run("mhr_plain.onnx", {"identity": ident2, "params": params2, "expr": expr2})
            j3d2 = run("head_tail.onnx", {"verts": v2, "skel": s2})[0]
            print("ref-pose j3d diff %.3e (my pose token diff %.3e)" % (
                float(np.abs(j3d2 - state["pose0"]["pred_keypoints_3d"].detach().cpu().numpy()).max()),
                float(np.abs(pose_token - ref_pose_token).max())), flush=True)
            ref3d = state["pose0"]["pred_keypoints_3d"].detach().cpu().numpy()
            refcrop = state["pose0"]["pred_keypoints_2d_cropped"].detach().cpu().numpy()
            print("layer0 j3d diff %.3e cropped diff %.3e tokens diff %.3e" % (
                float(np.abs(j3d - ref3d).max()), float(np.abs(cropped - refcrop).max()),
                float(np.abs(tokens - state["layer0_tokens"].detach().cpu().numpy()).max())),
                flush=True)
        print("layer %d done" % index, flush=True)

    final = run("decoder_norm.onnx", {"token": tokens})[0]
    body_token = final[0, 0]
    reference = np_in["reference_token"][:1024]
    delta = np.abs(body_token - reference)
    print("RESULT body token max %.4e mean %.4e" % (float(delta.max()), float(delta.mean())),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
