"""Torch-free flow_features body path: raw frame -> 1024-d token.

Crop (numpy/cv2), ray condition (numpy), backbone + decoder + head (ONNX).
Compared against the reference pipeline token.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
ONNX = ROOT / "native_engine" / "onnx" / "sam"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens

    # --- reference run (torch) for comparison ---
    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    # Imported after build_extractor registers the sam_3d_body package path.
    from sam_3d_body.data.transforms.bbox_utils import fix_aspect_ratio, get_warp_matrix
    model = extractor.estimator.model
    reference = {}
    original = model.decoder.forward

    def decoder_hook(*args, **kwargs):
        batch = kwargs.get("batch") or {}
        if "img" not in reference:
            reference["img"] = batch["img"].detach().cpu().numpy()
            reference["affine"] = batch["affine_trans"].detach().cpu().numpy()
            reference["ray"] = batch["ray_cond"].detach().cpu().numpy()
        return original(*args, **kwargs)

    model.decoder.forward = decoder_hook

    tracking = np.load(PROJECT / "tracking.npz")
    box = tracking["boxes"][0].copy()
    intrinsic = tracking["K"].copy()

    # --- torch-free front end ---
    stream = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = stream.read()
    stream.release()
    if not ok:
        raise RuntimeError("cannot read frame")

    x1, y1, x2, y2 = box
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
    side = max(x2 - x1, y2 - y1) * 1.25
    scale = np.array([side, side], dtype=np.float32)
    warp = get_warp_matrix(center, scale, 0.0, output_size=(512, 512))
    crop = cv2.warpAffine(frame, warp, (512, 512), flags=cv2.INTER_LINEAR)
    rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
    normalised = ((rgb - np.array(MEAN, np.float32)) / np.array(STD, np.float32))
    tensor = np.transpose(normalised, (2, 0, 1))[None]

    affine = warp[:2].astype(np.float32)
    print("warp", np.round(affine, 4).tolist(), flush=True)

    sessions = {}

    def run(name, feed):
        session = sessions.get(name)
        if session is None:
            session = ort.InferenceSession(str(ONNX / name), providers=["CPUExecutionProvider"])
            sessions[name] = session
        return session.run(None, feed)

    features = run("backbone.onnx", {"images": tensor})[0]
    print("backbone out", features.shape, flush=True)

    # ray condition from the same affine + intrinsics
    height = width = 512
    gx, gy = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    u = gx / affine[0, 0] - affine[0, 2] / affine[0, 0]
    v = gy / affine[1, 1] - affine[1, 2] / affine[1, 1]
    u = (u - intrinsic[0, 2]) / intrinsic[0, 0]
    v = (v - intrinsic[1, 2]) / intrinsic[1, 1]
    ray = np.stack([u, v], 0)[None].astype(np.float32)
    print("ray", ray.shape, flush=True)

    # condition info: CLIFF focal term; the reference uses a constant per batch
    condition = np.zeros((1, 3), dtype=np.float32)

    tokens, augment, image_feat, _pose = run("token_init.onnx", {
        "image_embeddings": features, "ray_cond": ray, "keypoints": np.zeros((1, 1, 3), np.float32),
        "condition_info": condition})
    print("tokens", tokens.shape, flush=True)

    model.decoder.forward = original
    if reference:
        ref_crop = reference["img"].reshape(3, 512, 512).transpose(1, 2, 0)
        mine = crop[:, :, ::-1].astype(np.float32) / 255.0
        print("crop diff %.3e" % float(np.abs(mine - ref_crop).max()), flush=True)
        print("affine diff %.3e" % float(np.abs(affine - reference["affine"].reshape(2, 3)).max()),
              flush=True)
        print("ray diff %.3e" % float(np.abs(ray - reference["ray"]).max()), flush=True)
    np.savez_compressed(ROOT / "native_engine" / "data" / "native_front.npz",
                        crop=crop, features=features, ray=ray, tokens=tokens)
    print("saved native_front.npz", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
