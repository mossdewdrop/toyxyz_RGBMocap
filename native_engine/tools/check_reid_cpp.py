"""Diff the native appearance-encoder path against the Python one.

The crops are the interesting part. They come out within one grey level of
`cv2.resize`, not identical: OpenCV's default path is its vectorised float
variant, which rounds differently from the exact 11-bit fixed-point maths (that
one matches `INTER_LINEAR_EXACT` bit for bit) and is not reproducible across
OpenCV builds. Both sides run the same OSNet service, so the feature comparison
isolates the crop and resize code.

The **boxes are pinned**, because they are this check's input and the detector's cuDNN plan is
not reproducible per process: with the default plan the box set moved between runs, the crops
with it, and the feature difference came out at 3.1e-3 on one run and 6.3e-3 on another —
over the 5e-3 bound, so the suite failed roughly one run in ten for a reason that had nothing
to do with the code under test. `RGB_MOCAP_CUDNN_ALGO` is the same knob
`check_detect_cpp.py` sets, and the product deliberately does not set it (a fixed plan costs
about half the detector's throughput).

usage: python native_engine/tools/check_reid_cpp.py [--project <dir>] [--gpu]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import native_cuda, native_reid  # noqa: E402
from mocap.person_tracking import appearance_crops  # noqa: E402

BIN = ROOT / "native_engine" / "build_gpu" / "Release"
CROP_LIMIT = 1          # grey levels
FEATURE_LIMIT = 5e-3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    parser.add_argument("--gpu", action="store_true")
    options = parser.parse_args()
    # The detector inherits this, so the boxes this check crops are the same on every run.
    os.environ.setdefault("RGB_MOCAP_CUDNN_ALGO", "DEFAULT")
    clip = Path(options.project) / "input.mp4"
    located = native_reid.resolve()
    if located is None:
        raise SystemExit("the native reid build or graph is missing")
    executable, model = located
    gpu = options.gpu or native_cuda.available()

    import cv2

    capture = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    frames = np.stack(frames)

    work = Path(tempfile.mkdtemp(prefix="reid_cpp_"))
    frames_path, boxes_path = work / "frames.npz", work / "boxes.npz"
    npy_path, crops_path, features_path = work / "crops.npz", work / "crops_cpp.npz", work / "features.npz"
    np.savez(frames_path, frames=frames)

    detect = [str(BIN / "detect_video.exe"), str(clip), "--frames", str(frames_path),
              "--out", str(boxes_path)]
    if gpu:
        detect.append("--gpu")
    result = subprocess.run(detect, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"detect_video failed:\n{result.stderr}")

    command = [str(BIN / "reid_crops.exe"), "--frames", str(frames_path),
               "--detections", str(boxes_path), "--dump-crops", str(crops_path),
               "--out", str(features_path)]
    if gpu:
        command.append("--gpu")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"reid_crops failed:\n{result.stderr}")
    print("  " + result.stdout.strip())

    with np.load(boxes_path) as archive:
        detections, counts = archive["detections"], archive["counts"]
    with np.load(crops_path) as archive:
        native_crops = archive["crops"]
    with np.load(features_path) as archive:
        native_features = archive["features"]

    reference_crops = []
    offset = 0
    for frame_index in range(len(counts)):
        count = int(counts[frame_index])
        rows = detections[offset:offset + count]
        offset += count
        staged = np.concatenate([rows[:, :4], np.arange(count)[:, None]], axis=1).astype(np.float32)
        if count:
            reference_crops.append(appearance_crops(frames[frame_index], staged, 0, count))
    reference_crops = np.concatenate(reference_crops) if reference_crops else np.zeros_like(native_crops)

    crop_error = int(np.abs(reference_crops.astype(np.int16) - native_crops.astype(np.int16)).max())
    differing = int((reference_crops != native_crops).sum())
    print(f"  crops: {native_crops.shape} differing bytes={differing} max|diff|={crop_error}")

    service = native_reid.NativeReidService(executable, model, gpu=gpu)
    try:
        reference_features = service.embed(reference_crops)
    finally:
        service.close()
    scale = float(np.abs(reference_features).max()) or 1.0
    feature_error = float(np.abs(reference_features - native_features).max())
    print(f"  features: {native_features.shape} max|diff|={feature_error:.3e} "
          f"relative={feature_error / scale:.3e}")

    ok = crop_error <= CROP_LIMIT and feature_error <= FEATURE_LIMIT
    print(f"\ncrops within {CROP_LIMIT} level: {crop_error <= CROP_LIMIT}; "
          f"features within {FEATURE_LIMIT:g}: {feature_error <= FEATURE_LIMIT}")
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
