"""Check the native people stage end to end.

Runs detection, tracking, appearance and identity in one pass from the decoded
clip and holds the result against the detector output it was built from: every
frame must carry an observation for each stable person, and that box must sit on
one of the detections. The project's recorded `tracking.npz` is not a useful
per-frame reference here - it holds one static box for every frame, from an
earlier path - so the detector output is the ground truth.

usage: python native_engine/tools/check_people_cpp.py [--project <dir>] [--gpu]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "people_stage.exe"
BOX_LIMIT = 2.0  # pixels


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    parser.add_argument("--gpu", action="store_true")
    options = parser.parse_args()
    project = Path(options.project)
    tracking_path = project / "tracking.npz"
    if not tracking_path.is_file():
        raise SystemExit(f"{project} has no recorded tracking")

    import cv2

    capture = cv2.VideoCapture(str(project / "input.mp4"))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    frames = np.stack(frames)
    frames_count = len(frames)

    work = Path(tempfile.mkdtemp(prefix="people_cpp_"))
    frames_path, out_path = work / "frames.npz", work / "people.npz"
    np.savez(frames_path, frames=frames)
    command = [str(EXE), "--frames", str(frames_path), "--out", str(out_path),
               "--root", str(ROOT)]
    if options.gpu:
        command.append("--gpu")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"people_stage failed:\n{result.stderr}")
    # The page's progress bar reads these lines; the last one has to be complete.
    reports = [line.split() for line in result.stdout.splitlines()
               if line.startswith("progress ")]
    complete = bool(reports) and reports[-1][1] == reports[-1][2] and reports[-1][3] == "people"
    print(f"  progress: {len(reports)} reports, last="
          f"{' '.join(reports[-1]) if reports else 'none'} -> {'OK' if complete else 'FAIL'}")
    if not complete:
        raise SystemExit("people progress was not reported")
    print("  " + result.stdout.strip().splitlines()[0])

    with np.load(out_path) as archive:
        person, frame_index, boxes = archive["person"], archive["frame"], archive["boxes"]
    if len(person) == 0:
        raise SystemExit("no observations were produced")

    counts = {int(value): int((person == value).sum()) for value in np.unique(person)}
    print(f"  people={len(counts)} observations per person={counts}")
    if len(counts) != 2:
        raise SystemExit(f"expected two people, found {len(counts)}")

    # The detector output quoted each tracked box, so every observation has to
    # overlap one detection closely.
    detect = [str(ROOT / "native_engine" / "build_gpu" / "Release" / "detect_video.exe"),
              str(project / "input.mp4"), "--frames", str(frames_path),
              "--out", str(work / "detections.npz")]
    if options.gpu:
        detect.append("--gpu")
    result = subprocess.run(detect, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("detect_video failed: " + result.stderr)
    with np.load(work / "detections.npz") as archive:
        detections, detection_counts = archive["detections"], archive["counts"]

    def iou(first, second):
        left = max(first[0], second[0])
        top = max(first[1], second[1])
        right = min(first[2], second[2])
        bottom = min(first[3], second[3])
        overlap = max(0.0, right - left) * max(0.0, bottom - top)
        area = (first[2] - first[0]) * (first[3] - first[1])
        other = (second[2] - second[0]) * (second[3] - second[1])
        return overlap / max(1e-6, area + other - overlap)

    # Detections are laid out per frame; walk them once to keep the offsets right.
    frame_offsets = np.concatenate([[0], np.cumsum(detection_counts)]).astype(int)
    worst = 1.0
    per_frame = 0
    for frame_index_native, box in zip(frame_index.astype(int), boxes):
        start = frame_offsets[frame_index_native]
        stop = frame_offsets[frame_index_native + 1]
        best = max((iou(box, row[:4]) for row in detections[start:stop]), default=0.0)
        worst = min(worst, best)
        per_frame += 1
    stable = [ident for ident, count in counts.items() if count == frames_count]
    # The stored box is the Kalman state, not the raw measurement, so it trails
    # the detection slightly; 0.85 still leaves no room for a wrong person.
    ok = len(stable) == 2 and worst >= 0.85
    print(f"  observations checked={per_frame}, stable people={len(stable)}, "
          f"worst IoU={worst:.4f} (limit 0.85)")
    # -- project mode: the files the later stages read ----------------------
    import json
    import shutil

    temp = work / "project"
    temp.mkdir()
    shutil.copy2(project / "input.mp4", temp / "input.mp4")
    shutil.copy2(project / "project.json", temp / "project.json")
    command = [str(EXE), "--project", str(temp), "--root", str(ROOT), "--write"]
    if options.gpu:
        command.append("--gpu")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("people_stage --write failed: " + result.stderr)
    print("  " + result.stdout.strip().splitlines()[-1])

    state = json.loads((temp / "people.json").read_text(encoding="utf-8"))
    table = np.load(temp / "people" / "observations.npz")
    print(f"  people.json: {len(state['people'])} people, "
          f"{len(table['person'])} observations")
    for entry in state["people"]:
        folder = temp / entry["preview"]
        with np.load(folder / "tracking.npz") as archive:
            boxes, observed, intrinsic = archive["boxes"], archive["observed"], archive["K"]
        written = int(table["person"].tolist().count(entry["id"]))
        consistent = (boxes.shape == (frames_count, 4) and observed.shape == (frames_count,) and
                      int(observed.sum()) == written and np.isfinite(boxes[observed]).all() and
                      intrinsic.shape == (3, 3))
        print(f"  person {entry['id']}: frames={frames_count} observed={int(observed.sum())} "
              f"declared={entry['observations']} consistent={consistent}")
        if not consistent or entry["observations"] != written:
            print(f"FAIL: person {entry['id']} artifacts disagree")
            return 1
        # The thumbnail is written by our own PNG encoder, so decode it back.
        from PIL import Image
        thumbnail = folder / "thumbnail.png"
        if not thumbnail.is_file():
            print(f"FAIL: person {entry['id']} has no thumbnail")
            return 1
        with Image.open(thumbnail) as picture:
            picture.load()
            print(f"            thumbnail {picture.size[0]}x{picture.size[1]} {picture.mode}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
