"""Diff the hand-lock plan and arm solve against `mocap/hand_lock.py`.

usage: runtime/python.exe native_engine/tools/check_hand_lock_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.correction import fk  # noqa: E402
from mocap.hand_lock import plan, solve  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
PLAN_LIMIT = 1e-12
ANGLE_LIMIT = 1e-3  # degrees
FPS = 30.0

REST = np.array([
    [0.0, 0.0, 0.0],
    [0.09, -0.06, 0.0],
    [-0.09, -0.06, 0.0],
    [0.0, 0.10, 0.0],
    [0.09, -0.46, 0.03],
    [-0.09, -0.46, 0.03],
    [0.0, 0.25, 0.0],
    [0.09, -0.87, -0.03],
    [-0.09, -0.87, -0.03],
    [0.0, 0.40, 0.0],
    [0.10, -0.94, 0.14],
    [-0.10, -0.94, 0.14],
    [0.0, 0.48, 0.0],
    [0.05, 0.48, 0.4],
    [-0.05, 0.48, 0.4],
    [0.0, 0.54, 0.0],
    [0.12, 0.52, 0.4],
    [-0.12, 0.52, 0.4],
    [0.20, 0.50, 0.4],
    [-0.20, 0.50, 0.4],
    [0.30, 0.44, 0.4],
    [-0.30, 0.44, 0.4],
], np.float64)

PALM = np.array([[0.0, -0.04, 0.02], [0.0, -0.04, 0.02]])


def build(rng: np.random.Generator, frames: int):
    """The hands settle on a table for a stretch, then lift away."""
    steps = np.arange(frames)
    rotation = np.zeros((frames, 22, 3))
    rotation[:, 0, 1] = 0.05 * np.sin(steps * 0.1)  # a slow turn of the whole body
    rotation[:, [16, 17], 0] = 0.7                  # arms held forward and down
    quats = Rotation.from_rotvec(rotation.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)[..., [3, 0, 1, 2]]
    roots = np.stack([np.zeros(frames), np.full(frames, 0.9), np.zeros(frames)], axis=1)
    joints, world = fk(REST, roots, quats)
    points = np.zeros((frames, 2, 3))
    for hand in (0, 1):
        offset = world[:, 20 + hand] @ PALM[hand]
        points[:, hand] = joints[:, 20 + hand] + offset
    # Press the palms down onto a low table, ramping in and out so the plateau is
    # slow enough to read as a contact.
    press = np.clip(np.minimum(steps - frames * 0.28, frames * 0.82 - steps) / 6.0,
                    0.0, 1.0)
    points[:, :, 1] = (1.0 - press)[:, None] * points[:, :, 1] + press[:, None] * (-1.15)
    points[:, :, 2] = points[:, :, 2] * 0.2 + 0.45
    return quats, roots, points, joints


def run(name: str, frames: int, preset: str, rng: np.random.Generator) -> bool:
    quats, roots, points, joints = build(rng, frames)
    floor = -1.2
    work = Path(tempfile.mkdtemp(prefix="hand_"))
    np.savez(work / "plan.npz", points=points.reshape(-1, 3), joints=joints.reshape(-1, 3),
             fps=np.array([FPS]), floor=np.array([floor]), flat=np.array([1]),
             weak=np.array([1 if preset == "weak" else 0]))
    process = subprocess.run([str(EXE), "--hand-plan", "--input", str(work / "plan.npz"),
                              "--out", str(work / "planned.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: --hand-plan failed: {process.stderr}")
    print("  " + process.stdout.strip())
    with np.load(work / "planned.npz") as archive:
        active = archive["active"].astype(bool)
        anchors = archive["anchors"].reshape(frames, 2, 3)
        segments = archive["segments"].reshape(-1, 6)

    expected_active, expected_anchors, expected_segments, _ = plan(
        points, joints, FPS, "flat", floor, None, preset)
    plan_ok = np.array_equal(active, expected_active)
    anchor_error = float(np.abs(anchors - expected_anchors).max())
    rows = np.asarray([[s["foot"], s["start"], s["end"], *s["anchor"]]
                       for s in expected_segments], np.float64).reshape(-1, 6)
    segment_ok = segments.shape == rows.shape and (
        segments.size == 0 or float(np.abs(segments - rows).max()) <= PLAN_LIMIT)

    # Arm solve towards the planned anchors.
    np.savez(work / "solve.npz", rest=REST, roots=roots, quats=quats,
             targets=expected_anchors.reshape(-1, 3),
             active=expected_active.astype(np.int64))
    process = subprocess.run([str(EXE), "--hand-solve", "--input", str(work / "solve.npz"),
                              "--out", str(work / "solved.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: --hand-solve failed: {process.stderr}")
    print("  " + process.stdout.strip())
    with np.load(work / "solved.npz") as archive:
        solved = archive["quats"].reshape(-1, 4)
    expected = solve(REST, roots, quats, expected_anchors, expected_active)
    delta = (Rotation.from_quat(solved[:, [1, 2, 3, 0]]).inv() *
             Rotation.from_quat(expected.reshape(-1, 4)[:, [1, 2, 3, 0]])).magnitude()
    angle_error = float(np.rad2deg(delta.max()))
    ok = plan_ok and anchor_error <= PLAN_LIMIT and segment_ok and angle_error <= ANGLE_LIMIT
    print(f"  {name}: frames={frames} contacts={int(active.sum())}/{int(expected_active.sum())} "
          f"segments={len(segments)}/{len(rows)} anchors={anchor_error:.3e} "
          f"quats={angle_error:.2e} deg -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(163)
    ok = []
    ok.append(run("table press", 56, "normal", rng))
    ok.append(run("weak preset", 44, "weak", rng))
    ok.append(run("short take", 10, "normal", rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
