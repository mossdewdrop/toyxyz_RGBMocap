"""Diff the contact pose plan against `mocap/contact_pose_plan.py`.

The reference drives scipy's trust-region-reflective least squares with a
coloured sparse-difference Jacobian; the C++ port uses the same residuals and a
projected Gauss-Newton active set over the same colouring, so the plans agree to
well under a millimetre rather than bit-for-bit.

usage: runtime/python.exe native_engine/tools/check_pose_plan_cpp.py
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

from mocap.contact_pose_plan import optimise  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 5e-3  # metres; same objective, different bounded optimiser
COST_LIMIT = 2e-3  # relative agreement of the objective itself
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


def build(rng: np.random.Generator, frames: int, sag: float):
    """A walking-ish sway; `sag` drops the goals below the floor."""
    wobble = rng.normal(scale=0.12, size=(frames, 22, 3))
    quats = Rotation.from_rotvec(wobble.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)
    quats = np.ascontiguousarray(quats[..., [3, 0, 1, 2]], np.float32)
    steps = np.arange(frames)
    roots = np.ascontiguousarray(np.stack([0.02 * np.sin(steps * 0.2),
                                           np.full(frames, 0.9),
                                           0.01 * steps / max(1, frames)], axis=1), np.float32)
    probes = np.zeros((frames, 4, 3))
    probes[:, :, 1] = -0.9 + rng.normal(scale=0.002, size=(frames, 4))
    probes[:, :, 0] = 0.09 * np.array([1.0, 1.0, -1.0, -1.0])
    probes[:, :, 2] = rng.normal(scale=0.01, size=(frames, 4))
    shift = np.zeros((frames, 3), np.float32)
    target_shift = np.zeros((frames, 3), np.float32)
    offsets = np.zeros((frames, 2, 3))
    offsets[:, :, 1] = -0.01 - sag
    active = np.zeros((frames, 2), bool)
    transition = np.zeros((frames, 2), bool)
    flight = np.zeros(frames, bool)
    quarter = frames // 4
    active[:quarter, 0] = True
    active[quarter:2 * quarter, 1] = True
    transition[2 * quarter:3 * quarter, :] = True
    transition[3 * quarter:, 0] = True
    flight[3 * quarter + quarter // 3:] = True
    return quats, roots, probes, shift, target_shift, offsets, active, transition, flight


def run(name: str, frames: int, sag: float, rng: np.random.Generator) -> bool:
    quats, roots, probes, shift, target_shift, offsets, active, transition, flight = \
        build(rng, frames, sag)
    floor = float(probes[..., 1].min())
    work = Path(tempfile.mkdtemp(prefix="pose_plan_"))
    np.savez(work / "in.npz", rest=REST, roots=roots, quats=quats, probes=probes,
             shift=shift, target_shift=target_shift, offsets=offsets,
             active=active.astype(np.int64), transition=transition.astype(np.int64),
             flight=flight.astype(np.int64), floor=np.array([floor]), fps=np.array([FPS]))
    solved = subprocess.run([str(EXE), "--pose-plan", "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if solved.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe failed: {solved.stderr}")
    print("  " + solved.stdout.strip())
    with np.load(work / "out.npz") as archive:
        planned_shift = archive["shift"]
        planned_offsets = archive["offsets"]
        planned_transition = archive["transition"].astype(bool)
        values = archive["report"]

    expected_offsets = offsets.copy()
    expected_transition = transition.copy()
    expected_shift, expected_report = optimise(
        REST, roots, quats, probes, shift.copy(), target_shift, expected_offsets,
        active, expected_transition, flight, floor, FPS)
    chain = expected_report["contact_chain_plan"]
    shift_error = float(np.abs(planned_shift[:, 1] - expected_shift[:, 1]).max())
    offset_error = float(np.abs(planned_offsets - expected_offsets).max())
    transition_ok = np.array_equal(planned_transition, expected_transition)
    cost_error = abs(values[0] - chain["cost_before"]) / max(1.0, chain["cost_before"])
    extras_ok = int(values[3]) == int(chain["transition_variables"])
    frozen_ok = int(values[4]) == int(chain["root_freeze_frames"])
    ok = (shift_error <= LIMIT and offset_error <= LIMIT and transition_ok
          and cost_error <= COST_LIMIT and extras_ok and frozen_ok)
    print(f"  {name}: frames={frames} variables={int(values[3])} "
          f"frozen={int(values[4])}/{int(chain['root_freeze_frames'])} "
          f"clearance={int(values[5])}/{int(chain['planned_free_foot_clearance_frames'])} "
          f"cost={float(values[0]):.3f}/{chain['cost_before']:.3f} "
          f"after={float(values[1]):.3f}/{chain['cost_after']:.3f} "
          f"shift={shift_error:.3e} offsets={offset_error:.3e} "
          f"transition={int(planned_transition.sum())}/{int(expected_transition.sum())} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(107)
    ok = []
    ok.append(run("walking schedule", 40, 0.0, rng))
    ok.append(run("sagging goals", 36, 0.03, rng))
    ok.append(run("short take", 12, 0.0, rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
