"""Diff the C++ resamplers against OpenCV and PIL.

The ReID path needs cv2.INTER_LINEAR and the camera path needs PIL's BICUBIC, so
both are checked here on the same crop of a real frame.

usage: python native_engine/tools/check_image_cpp.py [--project <dir>]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "image_probe.exe"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    options = parser.parse_args()
    clip = Path(options.project) / "input.mp4"

    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(clip))
    ok, frame = capture.read()
    if not ok:
        raise SystemExit(f"cannot decode {clip}")

    work = Path(tempfile.mkdtemp(prefix="image_cpp_"))
    problems = []

    # Bilinear, as the appearance encoder crops it.
    crop = frame[283:649, 317:486]
    reference = cv2.resize(crop, (128, 256))
    source = work / "crop.npz"
    np.savez(source, image=crop)
    output = work / "bilinear.npz"
    result = subprocess.run([str(EXE), "--input", str(source), "--width", "128", "--height",
                             "256", "--mode", "bilinear", "--out", str(output)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"image_probe failed:\n{result.stderr}")
    with np.load(output) as archive:
        got = archive["image"]
    difference = np.abs(got.astype(np.int16) - reference.astype(np.int16))
    print(f"  bilinear vs cv2:  max|diff|={int(difference.max())} "
          f"mean={difference.mean():.3f}")
    if int(difference.max()) > 1:
        problems.append("bilinear differs by more than one level")

    # Bicubic to the camera stage's target size.
    rgb = frame[:, :, ::-1]
    resized_reference = np.asarray(Image.fromarray(rgb).resize((512, 288),
                                                               Image.Resampling.BICUBIC))
    np.savez(source, image=rgb)
    output = work / "bicubic.npz"
    result = subprocess.run([str(EXE), "--input", str(source), "--width", "512", "--height",
                             "288", "--mode", "bicubic", "--out", str(output)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"image_probe failed:\n{result.stderr}")
    with np.load(output) as archive:
        got = archive["image"]
    difference = np.abs(got.astype(np.int16) - resized_reference.astype(np.int16))
    print(f"  bicubic vs PIL:   max|diff|={int(difference.max())} "
          f"mean={difference.mean():.3f}")
    # PIL quantises its coefficients to 22-bit fixed point and rounds each pass
    # separately, so a few levels of disagreement on a 3.75x downscale is expected.
    if int(difference.max()) > 4:
        problems.append("bicubic differs by more than four levels")

    print("OK" if not problems else "FAIL: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
