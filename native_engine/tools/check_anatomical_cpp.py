"""Diff the anatomical reach model against `mocap/anatomical_ik.py`.

Compares the per-frame maximum/minimum leg reach and the pelvis drop/lift they
allow, on synthetic SMPL-X poses: random hip/knee rotations, plus three target
bands that ask for a crouch, an over-reach and a comfortable stance.

usage: runtime/python.exe native_engine/tools/check_anatomical_cpp.py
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

from mocap.anatomical_ik import minimum_reach_lengths, reach_lengths  # noqa: E402
from mocap.correction import reachable_pelvis_drop, reachable_pelvis_lift  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-12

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
    [0.05, 0.48, 0.0],
    [-0.05, 0.48, 0.0],
    [0.0, 0.54, 0.0],
    [0.12, 0.52, 0.0],
    [-0.12, 0.52, 0.0],
    [0.20, 0.52, 0.0],
    [-0.20, 0.52, 0.0],
    [0.30, 0.52, 0.0],
    [-0.30, 0.52, 0.0],
], np.float64)


def world_of(rng: np.random.Generator, frames: int) -> np.ndarray:
    return Rotation.random(frames * 22, random_state=rng).as_matrix().reshape(frames, 22, 3, 3)


def pelvis_of(rng: np.random.Generator, frames: int):
    """Three target bands: a crouch, an over-reach and a comfortable stance."""
    steps = np.arange(frames)
    hips = np.zeros((frames, 2, 3))
    hips[:, 0] = np.stack([np.full(frames, 0.09),
                           -0.06 + 0.04 * np.sin(steps * 0.4),
                           np.zeros(frames)], axis=1)
    hips[:, 1] = np.stack([np.full(frames, -0.09),
                           -0.06 + 0.04 * np.cos(steps * 0.4),
                           np.zeros(frames)], axis=1)
    targets = hips.copy()
    third = max(1, frames // 3)
    targets[:third, :, 1] = hips[:third, :, 1] - 0.60   # too close: lift
    targets[third:2 * third, :, 1] = hips[third:2 * third, :, 1] - 0.90  # too far: drop
    targets[2 * third:, :, 1] = hips[2 * third:, :, 1] - 0.30  # comfortable
    targets[2 * third:, 0, 0] += 0.55
    active = np.zeros((frames, 2), bool)
    active[:, 0] = True
    active[::3, 1] = True
    return hips, targets, active


def run(name: str, world: np.ndarray, pelvis=None) -> bool:
    frames = len(world)
    work = Path(tempfile.mkdtemp(prefix="anatomical_"))
    payload = dict(rest=REST, world=world.reshape(frames, -1).astype(np.float64))
    if pelvis is not None:
        hips, targets, active = pelvis
        payload.update(hips=hips.reshape(-1, 3), targets=targets.reshape(-1, 3),
                       active=active.astype(np.int64))
    np.savez(work / "in.npz", **payload)
    result = subprocess.run([str(EXE), "--anatomical", "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe failed: {result.stderr}")
    print("  " + result.stdout.strip())
    with np.load(work / "out.npz") as archive:
        lengths = archive["lengths"]
        minimum = archive["minimum"]
        drop = archive["drop"]
        lift = archive["lift"]

    expected_lengths = reach_lengths(REST, world)
    expected_minimum = minimum_reach_lengths(REST, world)
    length_error = float(np.abs(lengths - expected_lengths).max())
    minimum_error = float(np.abs(minimum - expected_minimum).max())
    ok = max(length_error, minimum_error) <= LIMIT
    detail = (f"reach={expected_lengths.min():.4f}..{expected_lengths.max():.4f} "
              f"minimum={expected_minimum.min():.4f}..{expected_minimum.max():.4f} "
              f"lengths={length_error:.3e} minimum={minimum_error:.3e}")
    if pelvis is not None:
        hips, targets, active = pelvis
        expected_drop = reachable_pelvis_drop(hips, targets, expected_lengths, active)
        expected_lift = reachable_pelvis_lift(hips, targets, expected_minimum,
                                              expected_lengths, active)
        drop_error = float(np.abs(drop - expected_drop).max())
        lift_error = float(np.abs(lift - expected_lift).max())
        ok = ok and max(drop_error, lift_error) <= LIMIT
        detail += (f" drop={expected_drop.max():.4f}/{drop_error:.3e}"
                   f" lift={expected_lift.max():.4f}/{lift_error:.3e}")
    print(f"  {name}: {detail} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(83)
    ok = []
    ok.append(run("random poses", world_of(rng, 40)))
    world = world_of(rng, 42)
    ok.append(run("pelvis planning", world, pelvis_of(rng, 42)))
    # A straight-leg pose is the reach limit itself: the drop must stay zero
    # while the lift still sees the full flexion range.
    straight = np.tile(np.eye(3), (1, 22, 1, 1))
    ok.append(run("straight legs", straight, pelvis_of(rng, 1)))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
