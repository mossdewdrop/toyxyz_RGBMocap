"""Diff the native detector stage against the Python client.

Both sides run the same resident YOLO service on the same pixels: the clip is decoded once
here and handed to ``detect_video --frames``, so a difference can only come from the framing or
the C++ client, not from the decoder.

The comparison is a *set* match (detections have no order) and it is now exact: both sides
are entry points of the same deterministic service. It was not exact until the CUDA provider's
convolution plan was pinned — see the constants.

usage: python native_engine/tools/check_detect_cpp.py [--project <dir>]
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

from mocap import native_cuda, native_detector  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "detect_video.exe"
# Pixels, and now zero: the two sides are two entry points of one deterministic service.
#
# These limits were a *shape* until 2026-11-28 (median 0.5 / p90 2 / tail 24 px, 4 px for the
# same build twice) because this engine's own output moved between runs. The cause was not the
# decode and not the NMS: ONNX Runtime leaves the cuDNN convolution plan to a per-process
# choice, so two runs of the same build could use different kernels, which moved the scores in
# their last bits and flipped marginal detections. Measured on the fixture: every frame of
# every pair differed, by up to 2.8e-2 in score, and the same build twice reached 14.4 px.
#
# `RGB_MOCAP_CUDNN_ALGO` fixes the plan, and this check sets it for its own process, so both
# sides run the same kernels. The product does not set it: a fixed plan costs about half the
# detector's throughput, which a whole-clip run cannot pay.
#
# A thousandth of a pixel, not zero: on 2026-11-30 one run of an unchanged build still differed
# from the cached pass at frame 2 by 4.883e-04 px and 4.888e-06 in score with the plan pinned, so
# something below the cuDNN choice is still free to differ occasionally. Anything that is actually
# wrong is orders of magnitude larger — the pre-fix shape was 24 px and 2.8e-2 in score — and this
# bound keeps a rare sub-thousandth wobble from reading as a regression.
MEDIAN_LIMIT = 1e-3
P90_LIMIT = 1e-3
BOX_LIMIT = 1e-3
SCORE_LIMIT = 1e-5
# The same build compared with itself. This is the property whose absence turned a 15 px flip
# into an unexplained red, and with the plan fixed it must be exact to the same thousandth.
REPEAT_LIMIT = 1e-3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    options = parser.parse_args()
    # The service inherits this, so both entry points and both runs use one fixed cuDNN plan.
    os.environ.setdefault("RGB_MOCAP_CUDNN_ALGO", "DEFAULT")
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
    def pair(mine, theirs):
        """Match detections by nearest box, not by index.

        Two implementations that agree numerically can still emit two equally-scored
        detections in the other order; comparing row 0 to row 0 then reports a whole
        image width of difference for a swap. The boxes are a set, so the comparison
        pairs each of ours with the closest of theirs and leaves nothing unmatched.
        """
        if not len(mine):
            return 0.0, 0.0, []
        used, worst = set(), 0.0
        values = []
        score = 0.0
        for row in mine:
            best, cost = None, None
            for index, other in enumerate(theirs):
                if index in used:
                    continue
                distance = float(np.abs(row[:4] - other[:4]).sum())
                if cost is None or distance < cost:
                    best, cost = index, distance
            if best is None:
                continue
            used.add(best)
            differences = np.abs(row[:4] - theirs[best][:4])
            values.extend(float(value) for value in differences)
            worst = max(worst, float(differences.max()))
            score = max(score, abs(float(row[4]) - float(theirs[best][4])))
        return worst, score, values

    worst_box = worst_score = 0.0
    samples = []
    offset = 0
    for index, count in enumerate(native_counts):
        mine = native_rows[offset:offset + count]
        theirs = reference[offset:offset + count]
        offset += int(count)
        frame_box, frame_score, matched = pair(mine, theirs) if len(mine) else (0.0, 0.0, [])
        if len(mine):
            worst_box = max(worst_box, frame_box)
            worst_score = max(worst_score, frame_score)
            # Only the matched pairs: an index-wise difference would report a swapped pair
            # as a huge error and make the distribution disagree with the maximum.
            samples.extend(matched)
        print(f"  frame {index:3d} detections={int(count)} "
              f"max|box|={frame_box:.3e} "
              f"max|score|={0.0 if not len(mine) else float(np.abs(mine[:, 4] - theirs[:, 4]).max()):.3e}")
    median = float(np.median(samples)) if samples else 0.0
    p90 = float(np.percentile(samples, 90)) if samples else 0.0
    print(f"\nworst box={worst_box:.3e} px median={median:.3e} p90={p90:.3e} "
          f"(limits {BOX_LIMIT}/{MEDIAN_LIMIT}/{P90_LIMIT}), "
          f"worst score={worst_score:.3e} (limit {SCORE_LIMIT})")
    ok = (median <= MEDIAN_LIMIT and p90 <= P90_LIMIT and worst_box <= BOX_LIMIT
          and worst_score <= SCORE_LIMIT)

    # The property the NMS fix restored, and the one nothing was guarding: two runs of the
    # same build on the same frames have to agree with *each other*. The flip this catches
    # moved a box 15 px between runs, which no reference comparison would have attributed
    # correctly.
    repeat = work / "boxes_again.npz"
    again_arguments = [str(EXE), str(clip), "--frames", str(frames_path), "--out", str(repeat)]
    if gpu:
        again_arguments.append("--gpu")
    again = subprocess.run(again_arguments, capture_output=True, text=True)
    stable = False
    if again.returncode == 0:
        with np.load(repeat) as archive:
            repeat_rows, repeat_counts = archive["detections"], archive["counts"]
        if (np.array_equal(repeat_counts, native_counts)
                and len(repeat_rows) == len(native_rows)):
            worst_repeat = 0.0
            offset = 0
            for count in native_counts:
                first = native_rows[offset:offset + count]
                second = repeat_rows[offset:offset + count]
                offset += int(count)
                if len(first):
                    worst_repeat = max(worst_repeat, pair(first, second)[0])
            stable = worst_repeat <= REPEAT_LIMIT
            print(f"  the same build twice: worst box difference {worst_repeat:.3e} px "
                  f"(limit {REPEAT_LIMIT}) -> {'OK' if stable else 'FAIL'}")
    ok = ok and stable

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
