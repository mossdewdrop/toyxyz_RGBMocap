"""Diff the native detector stage against the Python client.

Both sides run the same resident YOLO service on the same pixels: the clip is
decoded once here and handed to ``detect_video --frames``, so a difference can
only come from the framing or the C++ client, not from the decoder.

usage: python native_engine/tools/check_detect_cpp.py [--project <dir>]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import native_cuda, native_detector  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "detect_video.exe"
BOX_LIMIT = 1.0     # pixels
SCORE_LIMIT = 2e-3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    options = parser.parse_args()
    clip = Path(options.project) / "input.mp4"
    located = native_detector.resolve()
    if located is None:
        raise SystemExit("the native detector build or graph is missing")
    executable, model = located
    gpu = native_cuda.available()

    import cv2

    capture = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    frames = np.stack(frames)
    print(f"clip={clip.name} frames={len(frames)} size={frames.shape[2]}x{frames.shape[1]}")

    work = Path(tempfile.mkdtemp(prefix="detect_cpp_"))
    frames_path = work / "frames.npz"
    boxes_path = work / "boxes.npz"
    np.savez(frames_path, frames=frames)
    arguments = [str(EXE), str(clip), "--frames", str(frames_path), "--out", str(boxes_path)]
    if gpu:
        arguments.append("--gpu")
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"detect_video failed:\n{result.stderr}")
    print("  " + result.stdout.strip())

    with np.load(boxes_path) as archive:
        native_rows, native_counts = archive["detections"], archive["counts"]

    rows = []
    with native_detector.DetectorService(executable, model, gpu=gpu) as service:
        for index, frame in enumerate(frames):
            boxes, scores = service.detect(index, frame)
            rows.append(np.c_[boxes, scores, np.zeros(len(scores), np.float32)])
    reference = np.concatenate(rows) if rows else np.zeros((0, 6), np.float32)

    print(f"  native rows={len(native_rows)} python rows={len(reference)}")
    if len(native_rows) != len(reference):
        print("FAIL: detection counts differ")
        return 1
    worst_box = worst_score = 0.0
    offset = 0
    for index, count in enumerate(native_counts):
        mine = native_rows[offset:offset + count]
        theirs = reference[offset:offset + count]
        offset += int(count)
        if len(mine):
            worst_box = max(worst_box, float(np.abs(mine[:, :4] - theirs[:, :4]).max()))
            worst_score = max(worst_score, float(np.abs(mine[:, 4] - theirs[:, 4]).max()))
        print(f"  frame {index:3d} detections={int(count)} "
              f"max|box|={0.0 if not len(mine) else float(np.abs(mine[:, :4] - theirs[:, :4]).max()):.3e} "
              f"max|score|={0.0 if not len(mine) else float(np.abs(mine[:, 4] - theirs[:, 4]).max()):.3e}")
    print(f"\nworst box={worst_box:.3e} px (limit {BOX_LIMIT}), "
          f"worst score={worst_score:.3e} (limit {SCORE_LIMIT})")
    ok = worst_box <= BOX_LIMIT and worst_score <= SCORE_LIMIT
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
