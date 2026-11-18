"""Diff the arm-planning primitives against `mocap/contact_arm_plan.py`.

usage: runtime/python.exe native_engine/tools/check_arm_plan_cpp.py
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

from mocap.contact_arm_plan import align_many, source_reach_gap  # noqa: E402
from mocap.correction import fk  # noqa: E402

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
    [0.05, 0.48, 0.30],
    [-0.05, 0.48, 0.30],
    [0.0, 0.54, 0.0],
    [0.12, 0.52, 0.30],
    [-0.12, 0.52, 0.30],
    [0.20, 0.50, 0.30],
    [-0.20, 0.50, 0.30],
    [0.30, 0.44, 0.30],
    [-0.30, 0.44, 0.30],
], np.float64)


def run_align(rng: np.random.Generator) -> bool:
    count = 12
    source = rng.normal(size=(count, 3))
    target = rng.normal(size=(count, 3))
    source[3] = [1.0, 0.0, 0.0]
    target[3] = [-1.0, 0.0, 0.0]  # antiparallel: exercises the fallback
    source[4] = [0.0, 1.0, 0.0]
    target[4] = [0.0, -1.0, 1e-9]
    work = Path(tempfile.mkdtemp(prefix="arm_"))
    np.savez(work / "in.npz", **{"from": source.reshape(-1), "to": target.reshape(-1)})
    process = subprocess.run([str(EXE), "--arm-plan", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"align: --arm-plan failed: {process.stderr}")
    print("  " + process.stdout.strip().splitlines()[0])
    with np.load(work / "out.npz") as archive:
        matrices = archive["matrices"].reshape(count, 3, 3)
    expected = align_many(source, target)
    error = float(np.abs(matrices - expected).max())
    ok = error <= LIMIT
    print(f"  align_many: count={count} max|diff|={error:.3e} -> {'OK' if ok else 'FAIL'}")
    return ok


def run_gap(rng: np.random.Generator, frames: int, hand: int) -> bool:
    wobble = rng.normal(scale=0.25, size=(frames, 22, 3))
    quats = Rotation.from_rotvec(wobble.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)[..., [3, 0, 1, 2]]
    roots = np.stack([np.zeros(frames), np.full(frames, 0.9), np.zeros(frames)], axis=1)
    joints, world = fk(REST, roots, quats)
    local = Rotation.from_quat(quats.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(frames, 22, 3, 3)
    palm = world[:, 20 + hand] @ np.array([0.0, -0.04, 0.02])
    sample = joints[:, 20 + hand] + palm
    target = sample + rng.normal(scale=0.15, size=(frames, 3))
    work = Path(tempfile.mkdtemp(prefix="arm_gap_"))
    np.savez(work / "in.npz", rest=REST, joints=joints.reshape(-1), world=world.reshape(-1),
             local=local.reshape(-1), targets=target.reshape(-1), sample=sample.reshape(-1),
             hand=np.array([hand]), collar=np.array([15.0]), elbow=np.array([60.0]))
    process = subprocess.run([str(EXE), "--arm-plan", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"gap: --arm-plan failed: {process.stderr}")
    print("  " + [line for line in process.stdout.splitlines() if line.startswith("reach-gap")][0])
    with np.load(work / "out.npz") as archive:
        gap = archive["gap"]
    expected = source_reach_gap(REST, joints, world, local, hand, target, sample, 15.0, 60.0)
    error = float(np.abs(gap - expected).max())
    ok = error <= LIMIT
    print(f"  reach_gap hand={hand}: frames={frames} max={expected.max():.4f} "
          f"max|diff|={error:.3e} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(179)
    ok = []
    ok.append(run_align(rng))
    ok.append(run_gap(rng, 6, 0))
    ok.append(run_gap(rng, 6, 1))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
