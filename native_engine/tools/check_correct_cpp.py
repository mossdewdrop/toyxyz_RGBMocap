"""Diff the C++ motion-correction pipeline against `mocap.correction.correct_arrays`.

Two passes per case:
  `assembly`   the reference's own plan is handed to the C++ solver, so roots and
               rotations must match to float32. This is the assertion.
  `end to end` the C++ pipeline plans for itself; the plans agree to a few
               millimetres, which the stiff knee IK can turn into a few degrees,
               so this pass is reported and only bounded loosely.

usage: runtime/python.exe native_engine/tools/check_correct_cpp.py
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

import mocap.contact_pose_plan as pose_module  # noqa: E402
from mocap.correction import correct_arrays  # noqa: E402
from mocap.hand_lock import apply as apply_hands  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "correct_take.exe"
ASSEMBLY_ROOT = 1e-4   # metres, against the reference's own plan
ASSEMBLY_ANGLE = 1e-2  # degrees
PLAN_ROOT = 2e-2       # metres, when each side plans for itself
PLAN_ANGLE = 15.0      # degrees; a few millimetres of goal near a stiff knee
# This synthetic take leaves most palm targets unreachable: the elbow, collar and
# swivel all sit on their bounds and the two solvers stop at different corners, so
# only the structure and the shared objective are asserted here. The arm numbers
# themselves are pinned by `check_arm_solve_cpp.py` and `check_palm_contacts_cpp.py`
# on takes whose supports are reachable.
HAND_ANGLE = 45.0  # degrees
FPS = 30.0

PALM = np.array([[0.0, -0.04, 0.02], [0.0, -0.04, 0.02]])
HAND_RANGES = [[(8, 26)], [(12, 30)]]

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

recorded = {}
_original_optimise = pose_module.optimise


def _recording(*args, **kwargs):
    shift, report = _original_optimise(*args, **kwargs)
    recorded["shift"] = np.array(shift, copy=True)
    recorded["offsets"] = np.array(args[6], copy=True)
    recorded["transition"] = np.array(args[8], copy=True)
    return shift, report


pose_module.optimise = _recording


def build(rng: np.random.Generator, frames: int, sag: float, preset: str = "normal"):
    """A walking sway with a stance schedule and confidence dropouts."""
    wobble = rng.normal(scale=0.10, size=(frames, 22, 3))
    quats = Rotation.from_rotvec(wobble.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)
    quats = np.ascontiguousarray(quats[..., [3, 0, 1, 2]], np.float32)
    steps = np.arange(frames)
    roots = np.ascontiguousarray(np.stack([0.03 * np.sin(steps * 0.2),
                                           np.full(frames, 0.9) + 0.005 * np.sin(steps * 0.5),
                                           0.02 * steps / max(1, frames)], axis=1), np.float32)
    probes = np.zeros((frames, 4, 3))
    probes[:, :, 1] = -0.9 - sag + rng.normal(scale=0.002, size=(frames, 4))
    probes[:, :, 0] = 0.09 * np.array([1.0, 1.0, -1.0, -1.0])
    probes[:, :, 2] = rng.normal(scale=0.01, size=(frames, 4))
    probabilities = np.ascontiguousarray(np.where(probes[:, :, 1] < -0.87, 0.92, 0.04), np.float64)
    quarter = max(1, frames // 4)
    probabilities[:quarter, 2:] = 0.04
    probabilities[quarter:2 * quarter, :2] = 0.04
    return quats, roots, probes, probabilities, preset


def solve(work: Path, payload: dict) -> dict:
    np.savez(work / "in.npz", **payload)
    process = subprocess.run([str(EXE), "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"correct_take failed: {process.stderr}")
    with np.load(work / "out.npz") as archive:
        return {"roots": archive["roots"], "quats": archive["quats"],
                "report": archive["report"], "stdout": process.stdout.strip()}


def compare(roots: np.ndarray, quats: np.ndarray, expected_root: np.ndarray,
            expected_quat: np.ndarray):
    root_error = float(np.abs(roots - expected_root).max())
    delta = (Rotation.from_quat(quats.reshape(-1, 4)[:, [1, 2, 3, 0]]).inv() *
             Rotation.from_quat(expected_quat.reshape(-1, 4)[:, [1, 2, 3, 0]])).magnitude()
    return root_error, float(np.rad2deg(delta.max()))


def run(name: str, frames: int, sag: float, preset: str, rng: np.random.Generator,
        ranges=None) -> bool:
    quats, roots, probes, probabilities, preset = build(rng, frames, sag, preset)
    work = Path(tempfile.mkdtemp(prefix="correct_"))
    base = {"rest": REST, "roots": roots, "quats": quats, "probes": probes,
            "probabilities": probabilities, "fps": np.array([FPS]),
            "preset": np.array([preset])}
    expected_root, expected_quat, report = correct_arrays(
        REST, roots, quats, probes, probabilities, FPS, floor=None, preset=preset,
        contact_ranges=ranges, pelvis_offset=0.0, mode="flat", foot_enabled=True)
    plan = {"plan_shift": recorded["shift"].reshape(-1),
            "plan_offsets": recorded["offsets"].reshape(-1),
            "plan_transition": recorded["transition"].reshape(-1).astype(np.float64)}

    if ranges is not None:
        base["contact_counts"] = np.array([len(track) for track in ranges], np.int64)
        base["contact_ranges"] = np.asarray([pair for track in ranges for pair in track],
                                            np.int64).reshape(-1, 2)
    assembly = solve(work, {**base, **plan})
    planned = solve(work, dict(base))
    print("  " + assembly["stdout"].splitlines()[0])
    assembly_root, assembly_angle = compare(assembly["roots"], assembly["quats"],
                                            expected_root, expected_quat)
    plan_root, plan_angle = compare(planned["roots"], planned["quats"],
                                    expected_root, expected_quat)
    values = assembly["report"]
    structure_ok = (int(values[1]) == int(report["contacts"]) and
                    int(values[2]) == len(report["segments"]) and
                    abs(float(values[3]) - float(report["floor"])) < 1e-9)
    ok = (structure_ok and assembly_root <= ASSEMBLY_ROOT and assembly_angle <= ASSEMBLY_ANGLE
          and plan_root <= PLAN_ROOT and plan_angle <= PLAN_ANGLE)
    print(f"  {name}: frames={frames} contacts={int(values[1])}/{int(report['contacts'])} "
          f"segments={int(values[2])}/{len(report['segments'])} "
          f"floor={values[3]:.5f}/{report['floor']:.5f} "
          f"goal={values[6]:.5f}/{report['max_contact_goal_error_m']:.5f} "
          f"ankle={values[12]:.4f}/{report['max_ankle_global_change_deg']:.4f} deg")
    print(f"  {name}: assembly roots={assembly_root:.3e} quats={assembly_angle:.2e} deg | "
          f"end-to-end roots={plan_root:.3e} quats={plan_angle:.2f} deg "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def run_hands(name: str, frames: int) -> bool:
    rng = np.random.default_rng(907)
    """The palm stage on top of the reference's own correction."""
    quats, roots, probes, probabilities, preset = build(rng, frames, 0.0, "normal")
    work = Path(tempfile.mkdtemp(prefix="correct_hands_"))
    expected_root, expected_quat, report = correct_arrays(
        REST, roots, quats, probes, probabilities, FPS, floor=None, preset=preset,
        pelvis_offset=0.0, mode="multi_level", foot_enabled=True)
    solution = np.array(expected_quat, copy=True)
    expected_hands = apply_hands(REST, roots.astype(np.float64), quats.astype(np.float64),
                                 expected_root.astype(np.float64), solution, PALM, FPS,
                                 "multi_level", report["floor"], preset, HAND_RANGES, True,
                                 lambda *a, **k: None)
    payload = {"rest": REST, "roots": roots, "quats": quats, "probes": probes,
               "probabilities": probabilities, "fps": np.array([FPS]),
               "preset": np.array([preset]),
               "plan_shift": recorded["shift"].reshape(-1),
               "plan_offsets": recorded["offsets"].reshape(-1),
               "plan_transition": recorded["transition"].reshape(-1).astype(np.float64),
               "palm_offsets": PALM.reshape(-1), "hand_lock": np.array([1.0]),
               "flat": np.array([0.0]),
               "hand_counts": np.array([len(track) for track in HAND_RANGES], np.int64),
               "hand_ranges": np.asarray([pair for track in HAND_RANGES for pair in track],
                                         np.int64).reshape(-1, 2)}
    result = solve(work, payload)
    for line in result["stdout"].splitlines():
        print("  " + line)
    root_error, angle_error = compare(result["roots"], result["quats"], expected_root, solution)
    numbers = dict(piece.split("=") for piece in
                   result["stdout"].splitlines()[1].split()[1:])
    counts_ok = (int(numbers["contacts"]) == int(expected_hands["contacts"])
                 and int(numbers["limited"]) == int(expected_hands["limited_frames"]))
    # This take leaves most palm targets unreachable, so the two solvers stop at
    # different box corners; compare the reported contact error relatively.
    reference_error = float(expected_hands["full_lock_palm_error_max_m"])
    error_ok = abs(float(numbers["error"]) - reference_error) <= max(1e-4, 0.01 * reference_error)
    ok = root_error <= ASSEMBLY_ROOT and angle_error <= HAND_ANGLE and counts_ok and error_ok
    print(f"  {name}: roots={root_error:.3e} quats={angle_error:.3f} deg "
          f"contacts={numbers['contacts']}/{expected_hands['contacts']} "
          f"limited={numbers['limited']}/{expected_hands['limited_frames']} "
          f"error={float(numbers['error']):.6f}/{expected_hands['full_lock_palm_error_max_m']:.6f}"
          f" -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    from mocap.correction import backend_available
    if not backend_available():
        # Nothing to diff against on this host: the compiled reference is the Windows build.
        print("  skipped: the correction reference runtime is only built for Windows")
        return 0
    rng = np.random.default_rng(131)
    ok = []
    ok.append(run("walking sway", 40, 0.0, "normal", rng))
    ok.append(run("low goals", 32, 0.03, "normal", rng))
    ok.append(run("strong preset", 36, 0.0, "strong", rng))
    ok.append(run("weak preset", 28, 0.0, "weak", rng))
    ok.append(run("manual timing", 40, 0.0, "normal", rng,
                  ranges=[[(0, 12), (20, 28)], [(6, 18)]]))
    ok.append(run_hands("hand lock", 40))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
