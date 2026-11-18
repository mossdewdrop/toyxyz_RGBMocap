"""Diff the C++ tracker against `mocap/tracker_numpy.py`.

Both run on the same cached detections, so this exercises the Kalman filter,
association, lifecycle and duplicate suppression with nothing else in between.
`--reid` additionally routes the appearance embeddings through the native crop
and OSNet path, which is the configuration the people stage actually uses.

usage: python native_engine/tools/check_track_cpp.py [--project <dir>] [--gpu] [--reid]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import native_cuda, native_reid  # noqa: E402
from mocap.person_tracking import NativeAppearanceEncoder  # noqa: E402
from mocap.tracker_numpy import Tracker  # noqa: E402

BIN = ROOT / "native_engine" / "build_gpu" / "Release"
BOX_LIMIT = 1e-3
SCORE_LIMIT = 1e-6


def run(command: list[str], what: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{what} failed:\n{result.stderr}")
    print("  " + result.stdout.strip())


def reference_tracks(detections, counts, fps, encoder) -> list[np.ndarray]:
    args = SimpleNamespace(track_high_thresh=.5, track_low_thresh=.1, new_track_thresh=.6,
                           track_buffer=60, match_thresh=.8, gmc_method='none',
                           with_reid=encoder is not None, proximity_thresh=.5,
                           appearance_thresh=.25, fuse_score=True)
    tracker = Tracker(args, frame_rate=fps)
    tracker.encoder = encoder
    rows = []
    offset = 0
    for frame in range(len(counts)):
        count = int(counts[frame])
        block = detections[offset:offset + count]
        offset += count
        size = block[:, 2:4] - block[:, 0:2]
        staged = np.concatenate([block[:, :2], size, np.arange(count)[:, None]],
                                axis=1).astype(np.float32)
        rows.append(np.asarray(tracker.update(staged, block[:, 4].astype(np.float32),
                                             image=frames_of[frame] if encoder else None),
                               np.float64))
    return rows


frames_of: list[np.ndarray] = []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--reid", action="store_true")
    options = parser.parse_args()
    project = Path(options.project)
    clip = project / "input.mp4"
    work = Path(tempfile.mkdtemp(prefix="track_cpp_"))
    boxes_path = work / "boxes.npz"
    features_path = work / "features.npz"
    gpu = options.gpu or native_cuda.available()

    if options.reid:
        import cv2
        capture = cv2.VideoCapture(str(clip))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames_of.append(frame)
        frames_path = work / "frames.npz"
        np.savez(frames_path, frames=np.stack(frames_of))
        command = [str(BIN / "detect_video.exe"), str(clip), "--frames", str(frames_path),
                   "--out", str(boxes_path)]
        if gpu:
            command.append("--gpu")
        run(command, "detect_video")
        located = native_reid.resolve()
        if located is None:
            raise SystemExit("the native reid build or graph is missing")
        command = [str(BIN / "reid_crops.exe"), "--frames", str(frames_path),
                   "--detections", str(boxes_path), "--out", str(features_path)]
        if gpu:
            command.append("--gpu")
        run(command, "reid_crops")
    else:
        command = [str(BIN / "detect_video.exe"), str(clip), "--out", str(boxes_path)]
        if gpu:
            command.append("--gpu")
        run(command, "detect_video")

    with np.load(boxes_path) as archive:
        detections, counts = archive["detections"], archive["counts"]
    frames = len(counts)
    fps = float(json.loads((project / "project.json").read_text(encoding="utf-8")).get("fps", 30))

    encoder = None
    service = None
    if options.reid:
        executable, model = native_reid.resolve()
        service = native_reid.NativeReidService(executable, model, gpu=gpu)
        encoder = NativeAppearanceEncoder(service)
    try:
        expected_rows = reference_tracks(detections, counts, fps, encoder)
    finally:
        if service is not None:
            service.close()

    command = [str(BIN / "track_boxes.exe"), "--detections", str(boxes_path), "--fps", f"{fps:g}",
               "--out", str(work / "tracks.npz")]
    if options.reid:
        command += ["--features", str(features_path)]
    else:
        command.append("--no-reid")
    run(command, "track_boxes")
    with np.load(work / "tracks.npz") as archive:
        native_rows, native_counts = archive["tracks"], archive["counts"]

    problems = []
    worst_box = worst_score = 0.0
    offset = 0
    for frame in range(frames):
        expected = expected_rows[frame]
        got = native_rows[offset:offset + int(native_counts[frame])]
        offset += int(native_counts[frame])
        if len(expected) != len(got):
            problems.append(f"frame {frame}: {len(got)} rows, expected {len(expected)}")
            print(f"  frame {frame:3d} rows={len(got):2d} expected={len(expected):2d}  MISMATCH")
            continue
        if len(expected) == 0:
            print(f"  frame {frame:3d} rows=0")
            continue
        ids_match = np.array_equal(expected[:, 4], got[:, 4])
        box_error = float(np.abs(expected[:, :4] - got[:, :4]).max())
        score_error = float(np.abs(expected[:, 5] - got[:, 5]).max())
        worst_box, worst_score = max(worst_box, box_error), max(worst_score, score_error)
        if not ids_match:
            problems.append(f"frame {frame}: track ids {got[:, 4]} vs {expected[:, 4]}")
        print(f"  frame {frame:3d} rows={len(got):2d} ids={'ok' if ids_match else 'DIFF'} "
              f"max|box|={box_error:.3e} max|score|={score_error:.3e}")

    print(f"\nworst box={worst_box:.3e} px (limit {BOX_LIMIT}), "
          f"worst score={worst_score:.3e} (limit {SCORE_LIMIT})")
    for problem in problems[:10]:
        print("  " + problem)
    ok = not problems and worst_box <= BOX_LIMIT and worst_score <= SCORE_LIMIT
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
