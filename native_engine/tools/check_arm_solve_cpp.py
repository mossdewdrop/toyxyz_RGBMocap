"""Diff the palm arm solve against `mocap/contact_arm_plan.py`.

usage: runtime/python.exe native_engine/tools/check_arm_solve_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.contact_arm_plan import solve as solve_arms  # noqa: E402
from mocap.hand_lock import samples  # noqa: E402
from mocap.palm_contact import Tracks, Window  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
# The reference hands this to scipy's trust-region solver, which stops on `ftol`
# after a few iterations; the port runs its own bounded Gauss-Newton to
# convergence, so the two end a little apart on a nonconvex problem with
# finite-difference Jacobians. The objective is assembled bit-for-bit, so the
# pre-solve cost is still compared tightly.
ANGLE_LIMIT = 4.0          # degrees
COST_AFTER_LIMIT = 0.02
CONTACT_ERROR_LIMIT = 1e-5  # metres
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
    [0.05, 0.48, 0.34],
    [-0.05, 0.48, 0.34],
    [0.0, 0.54, 0.0],
    [0.12, 0.52, 0.34],
    [-0.12, 0.52, 0.34],
    [0.20, 0.50, 0.34],
    [-0.20, 0.50, 0.34],
    [0.30, 0.44, 0.34],
    [-0.30, 0.44, 0.34],
], np.float64)

PALM = np.array([[0.0, -0.04, 0.02], [0.0, -0.04, 0.02]])


def build(rng: np.random.Generator, frames: int):
    steps = np.arange(frames)
    rotation = np.zeros((frames, 22, 3))
    rotation[:, 0, 1] = 0.04 * np.sin(steps * 0.1)
    rotation[:, [16, 17], 0] = 0.6
    rotation[:, [18, 19], 0] = 0.4
    quats = np.ascontiguousarray(
        Rotation.from_rotvec(rotation.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)[..., [3, 0, 1, 2]],
        np.float32)
    roots = np.ascontiguousarray(np.stack([np.zeros(frames), np.full(frames, 0.9),
                                           np.zeros(frames)], axis=1), np.float32)
    points, _, _ = samples(REST, roots.astype(np.float64), quats.astype(np.float64), PALM)
    ranges = [[(8, 26)], [(12, 30)]]
    return quats, roots, points, ranges


def run(name: str, frames: int, rng: np.random.Generator) -> bool:
    quats, roots, points, ranges = build(rng, frames)
    floor = float(points[..., 1].min())
    work = Path(tempfile.mkdtemp(prefix="arm_solve_"))
    np.savez(work / "in.npz", rest=REST, roots=roots, quats=quats, take_quats=quats,
             points=points.reshape(-1), palm_offsets=PALM.reshape(-1),
             floor=np.array([floor]), flat=np.array([1.0]), fps=np.array([FPS]),
             strength=np.array([1.0]), first=np.array([0], np.int64),
             counts=np.array([1, 1], np.int64),
             ranges=np.asarray([pair for track in ranges for pair in track], np.int64).reshape(-1, 2))
    process = subprocess.run([str(EXE), "--arm-solve", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: --arm-solve failed: {process.stderr}")
    for line in process.stdout.strip().splitlines():
        print("  " + line)
    with np.load(work / "out.npz") as archive:
        solved = archive["quats"].reshape(-1, 4)
        reports = archive["reports"].reshape(-1, 8)

    tracks = Tracks(points, ranges, floor, "flat")
    context = SimpleNamespace(geo=SimpleNamespace(rest=REST),
                              quat=quats.astype(np.float64),
                              offsets=PALM, strength=1.0, branch_cache={})
    context.asset = SimpleNamespace(window=lambda a, b, r, q: Window(context, r, q))
    expected, expected_report = solve_arms(context, roots.astype(np.float64),
                                           quats.astype(np.float64), ranges, tracks, FPS, first=0)
    delta = (Rotation.from_quat(solved[:, [1, 2, 3, 0]]).inv() *
             Rotation.from_quat(expected.reshape(-1, 4)[:, [1, 2, 3, 0]])).magnitude()
    angle_error = float(np.rad2deg(delta.max()))
    hands = expected_report.get("hands", [])
    reference_costs = [(hand["cost_before"], hand["cost_after"]) for hand in hands]
    cost_error = max((abs(reports[index, 0] - reference_costs[index][0])
                      for index in range(min(len(reports), len(reference_costs)))), default=0.0)
    final_error = max((abs(reports[index, 1] - reference_costs[index][1])
                       for index in range(min(len(reports), len(reference_costs)))), default=0.0)
    error_error = max((abs(reports[index, 3] - hands[index]["surface_contact_error_max_m"])
                       for index in range(min(len(reports), len(hands)))), default=0.0)
    contacts_ok = all(int(reports[index, 4]) == int(hands[index]["unresolved_full_contact_frames"])
                      for index in range(min(len(reports), len(hands))))
    limits_ok = all(int(reports[index, 5]) == int(hands[index]["selected_elbow_limit_deg"])
                    for index in range(min(len(reports), len(hands))))
    ok = (angle_error <= ANGLE_LIMIT and cost_error <= 1e-6 and final_error <= COST_AFTER_LIMIT
          and error_error <= CONTACT_ERROR_LIMIT and contacts_ok and limits_ok)
    print(f"  {name}: frames={frames} quats={angle_error:.3f} deg cost={cost_error:.3e} "
          f"final={final_error:.3e} contact_error={error_error:.3e} unresolved={contacts_ok} "
          f"limits={limits_ok} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(211)
    ok = []
    ok.append(run("both palms", 40, rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
