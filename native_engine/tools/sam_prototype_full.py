"""Full SAM token prototype: body + both hands, driven only by ONNX graphs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
ONNX = ROOT / "native_engine" / "onnx" / "sam"


def capture(extractor, project):
    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import extract_tokens

    model = extractor.estimator.model
    state = {}
    saved = {}

    def keep(name, original):
        saved[name] = original
        return original

    original = {
        "decoder": keep("decoder", model.decoder.forward),
        "decoder_hand": keep("decoder_hand", model.decoder_hand.forward),
        "fd": keep("fd", model.forward_decoder),
        "fdh": keep("fdh", model.forward_decoder_hand),
        "ray": keep("ray", model.ray_cond_emb.forward),
        "rayh": keep("rayh", model.ray_cond_emb_hand.forward),
        "cam": keep("cam", model.head_camera.perspective_projection),
        "camh": keep("camh", model.head_camera_hand.perspective_projection),
    }

    def decoder_hook(key, original_fn):
        def hook(*args, **kwargs):
            if key not in state:
                state[key] = dict(tokens=args[0].detach().clone(), image=args[1].detach().clone(),
                                  augment=args[2].detach().clone(), image_augment=args[3].detach().clone())
            return original_fn(*args, **kwargs)
        return hook

    model.decoder.forward = decoder_hook("body", original["decoder"])
    model.decoder_hand.forward = decoder_hook("hand", original["decoder_hand"])

    def fd_hook(prefix, original_fn, ray_key):
        def hook(*args, **kwargs):
            if prefix not in state:
                batch = kwargs.get("batch") or {}
                entry = dict(keypoints=kwargs["keypoints"].detach().clone(),
                             condition_info=kwargs["condition_info"].detach().clone(),
                             ray_cond=batch[ray_key].detach().clone())
                for name in ("affine_trans", "img_size"):
                    if name in batch:
                        shaped = batch[name].detach().clone()
                        shaped = shaped.reshape(shaped.shape[0] * shaped.shape[1], *shaped.shape[2:])
                        entry[name] = shaped
                state[prefix + "_in"] = entry
            return original_fn(*args, **kwargs)
        return hook

    model.forward_decoder = fd_hook("body", original["fd"], "ray_cond")
    model.forward_decoder_hand = fd_hook("hand", original["fdh"], "ray_cond_hand")

    def ray_hook(prefix, original_fn):
        def hook(image_embeddings, rays):
            if prefix + "_pre" not in state:
                state[prefix + "_pre"] = image_embeddings.detach().clone()
            return original_fn(image_embeddings, rays)
        return hook

    model.ray_cond_emb.forward = ray_hook("body", original["ray"])
    model.ray_cond_emb_hand.forward = ray_hook("hand", original["rayh"])

    def camera_hook(prefix, original_fn):
        def hook(points_3d, pred_cam, bbox_center, bbox_size, img_size, cam_int,
                 use_intrin_center=False):
            result = original_fn(points_3d, pred_cam, bbox_center, bbox_size, img_size, cam_int,
                                 use_intrin_center=use_intrin_center)
            if prefix + "_bbox" not in state and points_3d.shape[1] == 70:
                state[prefix + "_bbox"] = dict(
                    bbox_center=bbox_center.detach().clone(), bbox_size=bbox_size.detach().clone(),
                    cam_int=cam_int.detach().clone())
            return result
        return hook

    original_h2 = model.keypoint_token_update_fn_hand

    def h2_hook(start, image_embeddings, tokens_in, augment_in, pose_output, layer_idx):
        if "hand_layer0" not in state:
            state["hand_layer0"] = dict(
                tokens=tokens_in.detach().clone(), augment=augment_in.detach().clone(),
                pose={k: v.detach().clone() for k, v in pose_output.items() if torch.is_tensor(v)},
                layer=layer_idx, start=start)
        return original_h2(start, image_embeddings, tokens_in, augment_in, pose_output, layer_idx)

    model.keypoint_token_update_fn_hand = h2_hook
    model.head_camera.perspective_projection = camera_hook("body", original["cam"])
    model.head_camera_hand.perspective_projection = camera_hook("hand", original["camh"])

    original_hand_box = model._get_hand_box

    def hand_box_hook(pose_output, batch):
        left, right = original_hand_box(pose_output, batch)
        if "ref_hand_boxes" not in state:
            box = pose_output["mhr"]["hand_box"].detach().cpu().numpy()
            state["ref_hand_boxes"] = np.stack([left, right], axis=1)
            state["ref_hand_box_raw"] = box
        return left, right

    model._get_hand_box = hand_box_hook

    original_step = model.forward_step

    def step_hook(batch, decoder_type="body", **kwargs):
        if decoder_type + "_crop" not in state and "img" in batch:
            state[decoder_type + "_crop"] = batch["img"].detach().clone()
        return original_step(batch, decoder_type=decoder_type, **kwargs)

    model.forward_step = step_hook

    tracking = np.load(project / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    stream = cv2.VideoCapture(str(project / "input.mp4"))
    ok, frame = stream.read()
    stream.release()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, outputs = extract_tokens(extractor, image, boxes, k, placement=True)

    model.decoder.forward = original["decoder"]
    model.decoder_hand.forward = original["decoder_hand"]
    model.forward_decoder = original["fd"]
    model.forward_decoder_hand = original["fdh"]
    model.ray_cond_emb.forward = original["ray"]
    model.ray_cond_emb_hand.forward = original["rayh"]
    model.head_camera.perspective_projection = original["cam"]
    model.head_camera_hand.perspective_projection = original["camh"]
    model.keypoint_token_update_fn_hand = original_h2
    model._get_hand_box = original_hand_box
    model.forward_step = original_step
    state["reference"] = token.detach().clone()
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
    from sam_3d_body.data.transforms.bbox_utils import get_warp_matrix
    state = capture(extractor, PROJECT)
    model = extractor.estimator.model
    print("captured:", sorted(state), flush=True)


    sessions = {}

    def run(name, feed):
        session = sessions.get(name)
        if session is None:
            session = ort.InferenceSession(str(ONNX / name), providers=["CPUExecutionProvider"])
            sessions[name] = session
        return session.run(None, feed)

    # --- replace the captured body front end with our own crop / ray ---
    import cv2
    tracking = np.load(PROJECT / "tracking.npz")
    box = tracking["boxes"][0]
    intrinsic = tracking["K"]
    stream = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = stream.read()
    stream.release()
    centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], np.float32)
    side = float(max(box[2] - box[0], box[3] - box[1])) * 1.25
    warp = get_warp_matrix(centre, np.array([side, side], np.float32), 0.0, output_size=(512, 512))
    crop = cv2.warpAffine(frame, warp, (512, 512), flags=cv2.INTER_LINEAR)
    rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
    scaled = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    own_features = run("backbone.onnx", {"images": np.transpose(scaled, (2, 0, 1))[None]})[0]
    body_affine = warp[:2].astype(np.float64)
    grid = np.meshgrid(np.arange(512, dtype=np.float64), np.arange(512, dtype=np.float64))
    u = grid[0] / body_affine[0, 0] - body_affine[0, 2] / body_affine[0, 0]
    v = grid[1] / body_affine[1, 1] - body_affine[1, 2] / body_affine[1, 1]
    own_ray = np.stack([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                        (v - intrinsic[1, 2]) / intrinsic[1, 1]], 0)[None].astype(np.float32)
    state["body_pre"] = torch.from_numpy(own_features)
    state["body_in"]["ray_cond"] = torch.from_numpy(own_ray)
    print("own front: features %s ray %s" % (own_features.shape, own_ray.shape), flush=True)

    def branch(prefix, token_init, layers, norm, head_front, head_tail, camera, update,
               init_pose, init_camera):
        entry = state[prefix + "_in"]
        pre = state[prefix + "_pre"].detach().cpu().numpy()
        cond = entry["condition_info"].detach().cpu().numpy()
        rays = entry["ray_cond"].detach().cpu().numpy()
        if prefix == "hand":
            # Assembled by the driver: the traced concat of five blocks was unreliable.
            batch = pre.shape[0]
            blocks = np.load(str(ROOT / "native_engine" / "data" / "sam_hand" / "hand_blocks.npz"))
            estimate = np.concatenate([
                np.repeat(init_pose.reshape(1, 1, -1), batch, 0),
                np.repeat(init_camera.reshape(1, 1, -1), batch, 0)], axis=-1)
            init_input = np.concatenate([cond.reshape(batch, 1, -1), estimate], axis=-1)
            one, two, _three = run("hand_token_pieces.onnx", {
                "init_input": init_input, "prev_estimate": estimate,
                "keypoints": entry["keypoints"].detach().cpu().numpy()})
            # The traced prompt encoder emits an extra token, so the eager
            # constant is used instead.
            prompt = np.repeat(blocks["prompt_token"], batch, 0)
            tokens = np.concatenate([one, two, prompt,
                                     np.repeat(blocks["hand_box"][None], batch, 0),
                                     np.repeat(blocks["keypoint"][None], batch, 0),
                                     np.repeat(blocks["keypoint3d"][None], batch, 0)], axis=1)
            augment = np.zeros_like(tokens)
            augment[:, 1:2] = two
            augment[:, 2:3] = prompt
            image_feat = run("hand_image_cond.onnx",
                             {"image_embeddings": pre, "ray_cond": rays})[0]
            ref = state["hand"]["tokens"].detach().cpu().numpy()
            spans = {"pose": (0, 1), "prev": (1, 2), "prompt": (2, 3), "handbox": (3, 5),
                     "kp": (5, 75), "kp3d": (75, 145)}
            detail = " ".join("%s=%.2e" % (name, float(np.abs(tokens[:, a:b] - ref[:, a:b]).max()))
                              for name, (a, b) in spans.items())
            print("hand blocks:", detail, flush=True)
        else:
            feed = {"image_embeddings": pre, "ray_cond": rays, "condition_info": cond,
                    "keypoints": entry["keypoints"].detach().cpu().numpy()}
            tokens, augment, image_feat, _ = run(token_init, feed)
        if prefix == "hand":
            print("hand init tokens %s augment %s image %s" % (tokens.shape, augment.shape, image_feat.shape), flush=True)
        image_flat = np.transpose(image_feat.reshape(image_feat.shape[0], 1280, -1), (0, 2, 1))
        if prefix == "hand":
            image_aug = np.load(str(ROOT / "native_engine" / "data" / "sam_hand" / "hand_blocks.npz"))["image_augment"]
        else:
            image_aug = state[prefix]["image_augment"].detach().cpu().numpy()
        image_aug_flat = np.transpose(image_aug.reshape(image_aug.shape[0], 1280, -1), (0, 2, 1))
        bbox = state[prefix + "_bbox"]
        center = bbox["bbox_center"].detach().cpu().numpy()
        size = bbox["bbox_size"].detach().cpu().numpy()
        intrinsic = bbox["cam_int"].detach().cpu().numpy()
        affine = entry["affine_trans"].detach().cpu().numpy()
        crop = entry["img_size"].detach().cpu().numpy()
        for index in range(6):
            tokens = run(layers % index, {"token": tokens, "image": image_flat,
                                          "token_augment": augment,
                                          "image_augment": image_aug_flat})[0]
            if prefix == "hand" and index < 2:
                print("hand layer%d out tokens %s" % (index, tokens.shape), flush=True)
            pose_tokens = run(norm, {"token": tokens})[0][:, 0]
            # head graphs are batch-1 for the hand branch, so loop per hand
            j3ds, crops, depths = [], [], []
            cam_final = None
            for row in range(pose_tokens.shape[0]):
                one = pose_tokens[row:row + 1]
                identity, params, expr = run(head_front, {"token": one, "init": init_pose})
                verts, skel = run("mhr_plain.onnx", {"identity": identity, "params": params,
                                                     "expr": expr})
                j3ds.append(run(head_tail, {"verts": verts, "skel": skel})[0])
                cam_t, kps2d, depth, cropped = run(camera, {
                    "pose_token": one, "prev_camera": init_camera,
                    "points_3d": j3ds[-1],
                    "bbox_center": center[row:row + 1], "bbox_size": size[row:row + 1],
                    "cam_int": intrinsic[row:row + 1],
                    "affine_trans": affine[row:row + 1],
                    "crop_size": crop[row:row + 1]})
                if index < 5:
                    crops.append(cropped)
                    depths.append(depth)
                else:
                    cam_final = cam_t
            j3d = np.concatenate(j3ds, 0)
            if index == 0 and prefix == "hand" and "hand_layer0" in state:
                ref = state["hand_layer0"]
                print("hand L0 tokens %.3e augment %.3e j3d %.3e start %s" % (
                    float(np.abs(tokens - ref["tokens"].detach().cpu().numpy()).max()),
                    float(np.abs(augment - ref["augment"].detach().cpu().numpy()).max()),
                    float(np.abs(j3d - ref["pose"]["pred_keypoints_3d"].detach().cpu().numpy()).max()),
                    ref["start"]), flush=True)
            if index < 5:
                tokens, augment = run(update, {
                    "tokens": tokens, "augment": augment, "image_feature": image_feat,
                    "kps2d_cropped": np.concatenate(crops, 0),
                    "kps2d_depth": np.concatenate(depths, 0), "kps3d": j3d})
        normed = run(norm, {"token": tokens})[0]
        return normed[:, 0], normed, cam_final, j3d

    init_pose = model.init_pose.weight.detach().cpu().numpy()
    init_camera = model.init_camera.weight.detach().cpu().numpy()
    hand_pose = model.init_pose_hand.weight.detach().cpu().numpy()
    hand_camera = model.init_camera_hand.weight.detach().cpu().numpy()

    body, body_tokens, body_cam_t, body_joints = branch("body", "token_init.onnx", "decoder_layer%d.onnx", "decoder_norm.onnx",
                  "head_front.onnx", "head_tail.onnx", "camera_project.onnx",
                  "keypoint_update.onnx", init_pose, init_camera)

    # --- torch-free hand front end: body tokens -> hand boxes -> crops ---
    from sam_3d_body.data.transforms.bbox_utils import fix_aspect_ratio
    # forward_decoder hands back only the two hand-detection tokens (indices 3 and 4);
    # bbox_embed is per-token, so run it on the whole sequence and take those rows.
    # The graph already carries the sigmoid (its last node).
    box_pred = run("hand_box_head.onnx", {"tokens": body_tokens})[0][0][3:5] * 512.0
    if "--ref-boxes" in sys.argv:
        # Isolates front-end math from the bf16 body-token gap: feed the reference boxes.
        box_pred = state["ref_hand_box_raw"][0].astype(np.float32) * 512.0

    def hand_boxes(b):
        """Normalised 512-crop xyxy -> full-image centre/scale, per _get_hand_box."""
        centre = b[:, :2].astype(np.float64)
        side = b[:, 2:].max(axis=1, keepdims=True).repeat(2, axis=1)
        side = side / body_affine[0, 0]
        centre = (centre - body_affine[:2, 2]) / body_affine[0, 0]
        return centre, side

    hand_centres, hand_sizes, hand_features, hand_rays = [], [], [], []
    hand_rgb, hand_affines = [], []
    centres, sizes = hand_boxes(box_pred)
    for row, flip in ((0, True), (1, False)):
        # GetBBoxCenterScale(padding=0.9) -> aspect 0.75 -> square for 512x512
        scale = fix_aspect_ratio(sizes[row] * 0.9, 0.75)
        scale = fix_aspect_ratio(scale, 1.0)
        centre = centres[row]
        size = float(max(scale))
        source = frame[:, ::-1] if flip else frame
        cc = centre.copy()
        if flip:
            cc[0] = frame.shape[1] - cc[0] - 1
        hand_centres.append(cc)
        hand_sizes.append(size)
        warp = get_warp_matrix(cc.astype(np.float32),
                               np.array([size, size], np.float32), 0.0, output_size=(512, 512))
        crop = cv2.warpAffine(source, warp, (512, 512), flags=cv2.INTER_LINEAR)
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        hand_rgb.append(rgb)
        hand_affines.append(warp[:2].astype(np.float32))
        scaled = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
            [0.229, 0.224, 0.225], np.float32)
        hand_features.append(run("backbone.onnx", {"images": np.transpose(scaled, (2, 0, 1))[None]})[0])
        aff = warp[:2].astype(np.float64)
        u = grid[0] / aff[0, 0] - aff[0, 2] / aff[0, 0]
        v = grid[1] / aff[1, 1] - aff[1, 2] / aff[1, 1]
        hand_rays.append(np.stack([(u - intrinsic[0, 2]) / intrinsic[0, 0],
                                   (v - intrinsic[1, 2]) / intrinsic[1, 1]], 0))

    ref_pre = state["hand_pre"].detach().cpu().numpy()
    ref_ray = state["hand_in"]["ray_cond"].detach().cpu().numpy()
    ref_aff = state["hand_in"]["affine_trans"].detach().cpu().numpy().reshape(2, 2, 3)
    ref_bbox = state["hand_bbox"]
    hand_box_centres = np.stack(centres)
    hand_box_sizes = np.stack(sizes)
    state["hand_pre"] = torch.from_numpy(np.concatenate(hand_features, 0))
    state["hand_in"]["ray_cond"] = torch.from_numpy(np.stack(hand_rays, 0).astype(np.float32))
    state["hand_bbox"] = {
        "bbox_center": torch.from_numpy(np.stack(hand_centres).astype(np.float32)),
        "bbox_size": torch.from_numpy(np.array([s for s in hand_sizes], np.float32)),
        "cam_int": torch.from_numpy(np.repeat(intrinsic[None], 2, 0).astype(np.float32))}
    ref_crop = state["hand_crop"].detach().cpu().numpy().reshape(2, 3, 512, 512)
    for row in (0, 1):
        print("hand crop %d diff %.3e" % (
            row, float(np.abs(np.transpose(hand_rgb[row], (2, 0, 1)) - ref_crop[row]).max())),
            flush=True)
    print("hand affine diff %.3e ray diff %.3e feature diff %.3e" % (
        float(np.abs(np.stack(hand_affines) - ref_aff).max()),
        float(np.abs(state["hand_in"]["ray_cond"].numpy() - ref_ray).max()),
        float(np.abs(state["hand_pre"].numpy() - ref_pre).max())), flush=True)
    ref_box = state.get("ref_hand_box_raw")
    if ref_box is not None:
        print("ref hand_box_raw %s rows0/1 %s" % (
            ref_box.shape, np.round(ref_box[0, :2], 4).tolist()), flush=True)
    print("my  hand_box_raw %s" % (np.round(box_pred / 512.0, 4).tolist(),), flush=True)
    my_xyxy = np.concatenate([centres - sizes / 2, centres + sizes / 2], axis=1)
    print("ref xyxy %s" % (np.round(state["ref_hand_boxes"][0], 2).tolist(),), flush=True)
    print("my  xyxy %s" % (np.round(my_xyxy, 2).tolist(),), flush=True)
    print("ref aff0 %s" % (np.round(ref_aff[0], 3).tolist(),), flush=True)
    print("my  aff0 %s" % (np.round(hand_affines[0], 3).tolist(),), flush=True)
    print("ref centre/size %s %s" % (
        np.round(ref_bbox["bbox_center"].detach().cpu().numpy(), 2).tolist(),
        np.round(ref_bbox["bbox_size"].detach().cpu().numpy(), 2).tolist()), flush=True)
    print("my  centre/size %s %s" % (
        np.round(state["hand_bbox"]["bbox_center"].numpy(), 2).tolist(),
        np.round(state["hand_bbox"]["bbox_size"].numpy(), 2).tolist()), flush=True)
    print("own hand front: features %s rays %s" % (
        state["hand_pre"].shape, state["hand_in"]["ray_cond"].shape), flush=True)
    print("body done", flush=True)
    hand, _h, hand_cam_t, hand_joints = branch("hand", "hand_token_init.onnx", "hand_decoder_layer%d.onnx",
                  "hand_decoder_norm.onnx", "hand_head_front.onnx", "hand_head_tail.onnx",
                  "hand_camera_project.onnx", "hand_keypoint_update.onnx", hand_pose, hand_camera)
    print("hand done", flush=True)

    reference = state["reference"].detach().cpu().numpy()
    hand = hand.reshape(-1)
    combined = np.concatenate([body.reshape(-1), hand])
    delta = np.abs(combined - reference)
    cosine = float(np.dot(combined, reference) / (np.linalg.norm(combined) * np.linalg.norm(reference)))
    np.savez_compressed(ROOT / "native_engine" / "data" / "sam_token.npz",
                        native=combined.astype(np.float32),
                        reference=reference.astype(np.float32),
                        cam_t=body_cam_t.reshape(-1).astype(np.float32),
                        hips=body_joints[0][[9, 10]].reshape(-1).astype(np.float32),
                        hand_boxes=np.concatenate([hand_box_centres - hand_box_sizes / 2,
                                                   hand_box_centres + hand_box_sizes / 2],
                                                  axis=1).reshape(-1).astype(np.float32))
    print("RESULT body %.3e hand %.3e combined %.3e (max %.4f mean %.5f cos %.6f)" % (
        float(np.abs(body - reference[:1024]).max()),
        float(np.abs(hand - reference[1024:]).max()),
        float(delta.max()), float(delta.max()), float(delta.mean()), cosine), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
