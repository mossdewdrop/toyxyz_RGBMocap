"""Verify and export the head tail and camera projection modules."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens
    import sam_head_post

    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    model = extractor.estimator.model
    camera = model.head_camera

    state = {}
    original_projection = camera.perspective_projection

    def patched(points_3d, pred_cam, bbox_center, bbox_size, img_size, cam_int,
                use_intrin_center=False):
        result = original_projection(points_3d, pred_cam, bbox_center, bbox_size, img_size,
                                     cam_int, use_intrin_center=use_intrin_center)
        if "projection" not in state and points_3d.shape[1] == 70:
            state["projection"] = dict(
                points_3d=points_3d.detach().clone(), pred_cam=pred_cam.detach().clone(),
                bbox_center=bbox_center.detach().clone(), bbox_size=bbox_size.detach().clone(),
                img_size=img_size.detach().clone(), cam_int=cam_int.detach().clone(),
                result={k: (v.detach().clone() if torch.is_tensor(v) else v)
                        for k, v in result.items()})
        return result

    camera.perspective_projection = patched

    original_forward = camera.forward
    def patched_forward(x, init_estimate=None):
        out = original_forward(x, init_estimate)
        state.setdefault("camera_forward", (x.detach().clone(), out.detach().clone(), None if init_estimate is None else init_estimate.detach().clone()))
        return out
    camera.forward = patched_forward

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, _outputs = extract_tokens(extractor, image, boxes, k, placement=True)
    camera.perspective_projection = original_projection
    camera.forward = original_forward

    if "projection" not in state:
        print("no projection captured")
        return 1
    info = state["projection"]
    print("captured projection; kps", tuple(info["result"]["pred_keypoints_2d"].shape), flush=True)

    # --- camera projection module ---
    pose_token, pred_cam_ref, prev_camera = state["camera_forward"]
    proj = sam_head_post.CameraProject(camera, model).to(torch.device("cuda")).eval()
    with torch.no_grad():
        cam_t, kps2d, depth, cropped = proj(
            pose_token, prev_camera, info["points_3d"], info["bbox_center"], info["bbox_size"],
            info["img_size"], info["cam_int"],
            torch.zeros(1, 2, 3, device=torch.device("cuda")),
            torch.ones(1, 2, device=torch.device("cuda")))
        cam_check = proj.proj(pose_token) + (prev_camera if prev_camera is not None else 0)
    print("camera proj parity %.3e" % float((cam_check - pred_cam_ref).abs().max()), flush=True)
    print("cam_t parity %.3e" % float((cam_t - info["result"]["pred_cam_t"]).abs().max()), flush=True)
    print("kps2d parity %.3e" % float((kps2d - info["result"]["pred_keypoints_2d"]).abs().max()),
          flush=True)
    print("depth parity %.3e"
          % float((depth - info["result"]["pred_keypoints_2d_depth"]).abs().max()), flush=True)

    import onnx
    import onnxruntime as ort
    target = ROOT / "native_engine" / "onnx" / "sam" / "camera_project.onnx"
    args = (pose_token, prev_camera, info["points_3d"], info["bbox_center"],
            info["bbox_size"], info["img_size"], info["cam_int"],
            torch.zeros(1, 2, 3, device=torch.device("cuda")),
            torch.ones(1, 2, device=torch.device("cuda")))
    names = ["pose_token", "prev_camera", "points_3d", "bbox_center", "bbox_size",
             "img_size", "cam_int", "affine_trans", "crop_size"]
    torch.onnx.export(proj.eval(), args, str(target), opset_version=17, input_names=names,
                      output_names=["cam_t", "kps2d", "depth", "kps2d_cropped"],
                      do_constant_folding=True, dynamo=False)
    model_onnx = onnx.load(str(target), load_external_data=False)
    empty = len([n for n in model_onnx.graph.node if any(x == "" for x in n.input)])
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    actual = [i.name for i in model_onnx.graph.input]
    print("onnx inputs", actual, flush=True)
    by_name = dict(zip(names, args))
    by_name["crop_size"] = by_name["img_size"]
    feed = {n: by_name[n].detach().cpu().numpy() for n in actual}
    produced = session.run(None, feed)
    print("camera onnx nodes %d size %.2f MB empty %d" % (
        len(model_onnx.graph.node), target.stat().st_size / 1e6, empty), flush=True)
    print("onnx cam_t %.3e kps2d %.3e depth %.3e" % (
        float(np.abs(produced[0] - cam_t.detach().cpu().numpy()).max()),
        float(np.abs(produced[1] - kps2d.detach().cpu().numpy()).max()),
        float(np.abs(produced[2] - depth.detach().cpu().numpy()).max())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
