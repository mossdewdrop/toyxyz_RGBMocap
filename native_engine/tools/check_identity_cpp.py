"""Diff the C++ identity helpers against `mocap/person_tracking.py`.

Two parts: the upper-body colour signature on a real frame, and the tracker to
person registry driven by a scripted sequence that includes an occlusion, a
tracker id change and a third person appearing late.

usage: python native_engine/tools/check_identity_cpp.py [--project <dir>]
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

from mocap.person_tracking import IdentityRegistry, color_signature  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "identity_probe.exe"
# cv2 rounds its integer HSV and its SIMD bilinear differs by a level, so a few
# percent of the pixels land in a neighbouring histogram bin.
COLOR_MASS_LIMIT = 0.06


def scenario():
    """Frames, tracker ids and features for a scripted two-person sequence.

    Person 0 disappears for six frames and returns under a new tracker id, and a
    third person arrives late; both sides must make the same decisions.
    """
    rng = np.random.default_rng(7)
    dimensions = 32
    base = rng.normal(size=(3, dimensions)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    colours = rng.random((3, 144)).astype(np.float32)
    colours /= np.linalg.norm(colours, axis=1, keepdims=True)

    def feature(person):
        value = base[person] + rng.normal(scale=0.04, size=dimensions).astype(np.float32)
        return (value / np.linalg.norm(value)).astype(np.float32)

    seen = []
    for frame in range(60):
        people = [0] if frame < 40 else [0, 1]
        if 20 <= frame < 26:
            people = []
        for person in people:
            track = 9 if (person == 0 and frame >= 30) else person + 1
            box = [100 + person * 200, 100, 180 + person * 200, 400]
            seen.append((frame, track, person, np.asarray(box, np.float32), feature(person),
                         colours[person]))
        if frame == 45:
            seen.append((frame, 11, 2, np.asarray([500, 120, 580, 420], np.float32),
                         feature(2), colours[2]))
    return seen


def dry_run(seen):
    """Person ids from the reference registry, so the script can observe by id."""
    registry = IdentityRegistry(30.0)
    ids = []
    for frame, track, person, box, feature, colour in seen:
        ids.append(registry.identify(track, frame, box, feature, (), colour))
        registry.observe(ids[-1], frame, feature, True, colour, box)
    return ids


def build_script(seen, ids):
    steps, boxes, features, colors = [], [], [], []
    for (frame, track, person, box, feature, colour), ident in zip(seen, ids):
        steps.append([track, frame, 0, 0])
        boxes.append(box)
        features.append(feature)
        colors.append(colour)
        steps.append([ident, frame, 0, 1])
        boxes.append(box)
        features.append(feature)
        colors.append(colour)
    return (np.asarray(steps, np.int64), np.asarray(boxes, np.float32),
            np.asarray(features, np.float32), np.asarray(colors, np.float32))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    options = parser.parse_args()
    problems = []
    work = Path(tempfile.mkdtemp(prefix="identity_cpp_"))

    # -- colour signature ---------------------------------------------------
    import cv2
    capture = cv2.VideoCapture(str(Path(options.project) / "input.mp4"))
    ok, frame = capture.read()
    if not ok:
        raise SystemExit("cannot decode the clip")
    boxes = np.asarray([[317.0, 284.0, 487.0, 649.0], [1118.0, 297.0, 1295.0, 664.0]], np.float32)
    frames_path, boxes_path = work / "frames.npz", work / "boxes.npz"
    np.savez(frames_path, frames=np.stack([frame, frame]))
    np.savez(boxes_path, boxes=boxes)
    output = work / "signatures.npz"
    result = subprocess.run([str(EXE), "color", "--frames", str(frames_path), "--boxes",
                             str(boxes_path), "--out", str(output)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"identity_probe failed:\n{result.stderr}")
    with np.load(output) as archive:
        native = archive["signatures"]
    reference = np.stack([color_signature(frame, box) for box in boxes])
    # The signature is square-rooted, so a bin holding a handful of pixels swings
    # a long way; the meaningful measure is how much probability mass differs.
    error = float(np.abs(native - reference).max())
    mass = float(np.abs(native.astype(np.float64) ** 2 -
                        reference.astype(np.float64) ** 2).sum() / 2.0)
    print(f"  colour signature: max|diff|={error:.3e} mass moved={mass:.4f}")
    if mass > COLOR_MASS_LIMIT:
        problems.append(f"colour signature moved {mass:.3f} of the mass")

    # -- registry -----------------------------------------------------------
    seen = scenario()
    ids = dry_run(seen)
    steps, script_boxes, script_features, script_colors = build_script(seen, ids)
    script_path = work / "script.npz"
    np.savez(script_path, steps=steps, boxes=script_boxes, features=script_features,
             colors=script_colors)
    output = work / "decisions.npz"
    result = subprocess.run([str(EXE), "sequence", "--sequence", str(script_path), "--out",
                             str(output)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"identity_probe failed:\n{result.stderr}")
    print("  " + result.stdout.strip())
    with np.load(output) as archive:
        native_people = archive["people"]
        native_decisions = archive["decisions"]

    registry = IdentityRegistry(30.0)
    expected_people = []
    for step, box, feature, color in zip(steps, script_boxes, script_features, script_colors):
        track_id, frame_id, mask, kind = (int(value) for value in step)
        occupied = [ident for ident in range(1, 33) if mask & (1 << ident)]
        if kind == 0:
            expected_people.append(registry.identify(track_id, frame_id, box, feature,
                                                     occupied, color))
        else:
            registry.observe(track_id, frame_id, feature, mask == 0, color, box)
            expected_people.append(track_id)
    mismatches = int((np.asarray(expected_people) != native_people).sum())
    print(f"  registry: steps={len(steps)} people={len(registry.people)}"
          f" mismatched assignments={mismatches}")
    print(f"  decisions: native={len(native_decisions)} python={len(registry.decisions)}")
    if mismatches:
        problems.append(f"{mismatches} assignments differ")
    if len(native_decisions) != len(registry.decisions):
        problems.append("decision counts differ")

    print("OK" if not problems else "FAIL: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
