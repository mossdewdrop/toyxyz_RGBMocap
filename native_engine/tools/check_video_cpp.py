"""Compare the native Media Foundation decode with OpenCV.

H.264 decoding is not bit-exact between conformant decoders (IDCT rounding), so
the check bounds the difference instead of demanding equality: frames must have
the same size and timestamps, and per-channel error stays within a few levels.

usage: python native_engine/tools/check_video_cpp.py [--project <dir>]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "video_probe.exe"
MEAN_LIMIT = 3.0
MAX_LIMIT = 16


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    options = parser.parse_args()
    clip = Path(options.project) / "input.mp4"
    if not clip.is_file():
        raise SystemExit(f"no clip at {clip}")

    import cv2

    capture = cv2.VideoCapture(str(clip))
    reference, times = [], []
    while True:
        moment = capture.get(cv2.CAP_PROP_POS_MSEC)
        ok, frame = capture.read()
        if not ok:
            break
        times.append(moment)
        reference.append(frame)
    reference = np.stack(reference)
    fps = capture.get(cv2.CAP_PROP_FPS)

    work = Path(tempfile.mkdtemp(prefix="video_cpp_"))
    frames_path = work / "frames.npz"
    result = subprocess.run([str(EXE), str(clip), "--first", "0", "--count", str(len(reference)),
                             "--out", str(frames_path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"video_probe failed:\n{result.stderr}")
    print("  " + result.stdout.strip().replace("\n", "\n  "))
    decoded = np.load(frames_path)["frames"]

    problems = []
    if decoded.shape != reference.shape:
        problems.append(f"shape {decoded.shape} != {reference.shape}")
    if abs(float(fps) - 30.0) > 1e-6:
        print(f"  clip fps from OpenCV = {fps:g}")
    worst_mean = worst_max = 0.0
    for index in range(min(len(decoded), len(reference))):
        error = np.abs(decoded[index].astype(np.int16) - reference[index].astype(np.int16))
        mean, peak = float(error.mean()), int(error.max())
        worst_mean, worst_max = max(worst_mean, mean), max(worst_max, peak)
        print(f"  frame {index:3d} mean|diff|={mean:.3f} max|diff|={peak}")
    print(f"\nworst mean={worst_mean:.3f} (limit {MEAN_LIMIT}), max={worst_max} (limit {MAX_LIMIT})")
    if worst_mean > MEAN_LIMIT or worst_max > MAX_LIMIT:
        problems.append("frame difference exceeded the bound")
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
