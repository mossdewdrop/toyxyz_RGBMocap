"""Diff the temporal root plan against `mocap/contact_temporal_root.py`.

The reference drives scipy's trust-region-reflective least squares; the C++ port
uses a projected Gauss-Newton active set on the same residuals and analytic
Jacobian, so the plans agree to well under a millimetre rather than bit-for-bit.

usage: runtime/python.exe native_engine/tools/check_temporal_root_cpp.py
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

from mocap.contact_temporal_root import optimise  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 3e-4  # metres; same objective, different bounded optimiser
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


def build(rng: np.random.Generator, frames: int, lift: float):
    """A slow sway plus a stance schedule; `lift` raises the goals off the floor."""
    wobble = rng.normal(scale=0.12, size=(frames, 22, 3))
    quats = Rotation.from_rotvec(wobble.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)
    quats = np.ascontiguousarray(quats[..., [3, 0, 1, 2]], np.float32)
    steps = np.arange(frames)
    roots = np.ascontiguousarray(np.stack([0.02 * np.sin(steps * 0.2),
                                           np.full(frames, 0.9),
                                           0.01 * steps / max(1, frames)], axis=1), np.float32)
    probes = np.zeros((frames, 4, 3))
    probes[:, :, 1] = -0.9 + lift + rng.normal(scale=0.002, size=(frames, 4))
    probes[:, :, 0] = 0.09 * np.array([1.0, 1.0, -1.0, -1.0])
    probes[:, :, 2] = rng.normal(scale=0.01, size=(frames, 4))
    shift = np.zeros((frames, 3), np.float32)
    target_shift = np.zeros((frames, 3), np.float32)
    offsets = np.zeros((frames, 2, 3))
    active = np.zeros((frames, 2), bool)
    transition = np.zeros((frames, 2), bool)
    flight = np.zeros(frames, bool)
    quarter = frames // 4
    active[:quarter, 0] = True
    active[quarter:3 * quarter, 1] = True
    transition[3 * quarter:, :] = True
    flight[3 * quarter + quarter // 2:] = True
    offsets[:, :, 1] = -0.01
    return quats, roots, probes, shift, target_shift, offsets, active, transition, flight


def run(name: str, frames: int, lift: float, rng: np.random.Generator) -> bool:
    quats, roots, probes, shift, target_shift, offsets, active, transition, flight = \
        build(rng, frames, lift)
    floor = float(probes[..., 1].min())
    work = Path(tempfile.mkdtemp(prefix="temporal_root_"))
    np.savez(work / "in.npz", rest=REST, roots=roots, quats=quats, probes=probes,
             shift=shift, target_shift=target_shift, offsets=offsets,
             active=active.astype(np.int64), transition=transition.astype(np.int64),
             flight=flight.astype(np.int64), floor=np.array([floor]), fps=np.array([FPS]))
    solved = subprocess.run([str(EXE), "--temporal-root", "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if solved.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe failed: {solved.stderr}")
    print("  " + solved.stdout.strip())
    with np.load(work / "out.npz") as archive:
        planned = archive["shift"]
        report = archive["report"]

    expected, expected_report = optimise(REST, roots, quats, probes, shift.copy(), target_shift,
                                         offsets, active, transition, flight, floor, FPS)
    error = float(np.abs(planned[:, 1] - expected[:, 1]).max())
    cost_error = abs(report[0] - expected_report["contact_temporal_root"]["cost_before"])
    frozen_error = abs(report[4] - expected_report["contact_temporal_root"]["frozen_frames"])
    ok = error <= LIMIT and cost_error <= 1e-6 and frozen_error == 0
    print(f"  {name}: frames={frames} frozen={int(expected_report['contact_temporal_root']['frozen_frames'])} "
          f"move={expected_report['contact_temporal_root']['additional_root_height_max_m']:.5f} m "
          f"root={error:.3e} cost_before={cost_error:.3e} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(101)
    ok = []
    ok.append(run("stance schedule", 40, 0.0, rng))
    ok.append(run("raised goals", 30, 0.05, rng))
    ok.append(run("no plan", 12, 0.0, rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
