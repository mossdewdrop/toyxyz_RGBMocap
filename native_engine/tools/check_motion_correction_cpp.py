"""Diff the linked Kimodo solver glue against the shipped Python module.

Builds synthetic SMPL-X motion, runs `mocap.correction.backend()` exactly as
`correct_arrays` does, and compares the corrected roots/rotations with
`correct_motion.exe`. Both sides link the same upstream solver, so the expected
agreement is bit-for-bit in float32.

usage: runtime/python.exe native_engine/tools/check_motion_correction_cpp.py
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

from mocap.correction import PARENTS, backend  # noqa: E402
from mocap.mixamo_rig import align  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "correct_motion.exe"
LIMIT = 1e-7  # float32 storage scale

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


def offsets() -> list:
    rest = REST.copy()
    for joint in range(1, 22):
        rest[joint] = REST[joint] - REST[PARENTS[joint]]
    return rest.tolist()


def axes() -> np.ndarray:
    return np.ascontiguousarray(
        [align([0, -1, 0], REST[knee] - REST[hip]) @ np.array([1.0, 0.0, 0.0])
         for hip, knee in ((1, 4), (2, 5))], np.float64).reshape(-1)


def synthetic(rng: np.random.Generator, frames: int, stance: bool):
    """A slow sway with either a stance schedule or no contacts at all."""
    steps = np.arange(frames)
    # Small deviations keep the pose plausible, so the targets ask for a normal
    # stance instead of an impossible twist.
    wobble = rng.normal(scale=0.12, size=(frames, 22, 3))
    quats = Rotation.from_rotvec(wobble.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)[..., [3, 0, 1, 2]]
    roots = np.stack([0.02 * np.sin(steps * 0.2), 0.9 + 0.01 * np.cos(steps * 0.3),
                      0.01 * steps / max(1, frames)], axis=1)
    contacts = np.zeros((frames, 4), np.float32)
    targets = np.zeros((frames, 2, 3), np.float32)
    for frame in range(frames):
        for foot in (0, 1):
            ankle = 7 if foot == 0 else 8
            hip = 1 if foot == 0 else 2
            targets[frame, foot] = [roots[frame, 0] + REST[hip, 0] * 0.5,
                                    roots[frame, 1] - 0.82,
                                    roots[frame, 2] + 0.02 * np.sin(frame * 0.15 + foot)]
            if stance:
                quarter = frames // 4
                active = (frame < quarter) if foot == 0 else (frame >= quarter)
                if foot == 1 and frame >= 3 * quarter:
                    active = False
                contacts[frame, 2 * foot] = 1.0 if active else 0.0
    return (np.ascontiguousarray(quats, np.float32), np.ascontiguousarray(roots, np.float32),
            contacts, np.ascontiguousarray(targets, np.float32))


def python_solve(quats, roots, contacts, targets):
    module = backend()
    q = quats.copy()
    r = roots.copy()
    zero = np.zeros(len(r), np.float32)
    plane = np.zeros((len(r), 4), np.float32)
    plane[:, [0, 2]] = contacts[:, [0, 2]]
    metrics = module.correct_motion(
        r.reshape(-1), q.reshape(-1), r.copy().reshape(-1), q.copy().reshape(-1),
        zero, zero, zero, zero, zero, zero, plane.reshape(-1),
        PARENTS, offsets(), [[0.0, 0.0, 0.0, 1.0] for _ in PARENTS],
        20, 21, 7, 8, 0.5, 0.04, False, targets.reshape(-1), axes())
    return module, q, r, metrics


def run(name: str, frames: int, stance: bool, rng: np.random.Generator) -> bool:
    quats, roots, contacts, targets = synthetic(rng, frames, stance)
    module, expected_q, expected_r, metrics = python_solve(quats, roots, contacts, targets)
    work = Path(tempfile.mkdtemp(prefix="motion_correction_"))
    np.savez(work / "in.npz", parents=np.asarray(PARENTS, np.int64),
             reference=REST - np.vstack([REST[0], REST[PARENTS[1:]]]),
             rotations=quats, roots=roots, targets=targets, contacts=contacts, axes=axes())
    solved = subprocess.run([str(EXE), "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if solved.returncode != 0:
        raise SystemExit(f"{name}: correct_motion failed: {solved.stderr}")
    print("  " + solved.stdout.strip())
    with np.load(work / "out.npz") as archive:
        rotations = archive["rotations"]
        roots_out = archive["roots"]
        measured = archive["metrics"]

    rotation_error = float(np.abs(rotations - expected_q).max())
    root_error = float(np.abs(roots_out - expected_r).max())
    delta_error = abs(measured[0] * 180.0 / np.pi
                      - float(metrics["max_added_knee_rotation_deg"]))
    flex_error = abs(measured[1] * 180.0 / np.pi
                     - float(metrics["max_corrected_knee_flex_deg"]))
    ok = max(rotation_error, root_error, delta_error, flex_error) <= LIMIT
    print(f"  {name}: frames={frames} contacts={int(contacts[:, [0, 2]].sum())} "
          f"knee_delta={float(metrics['max_added_knee_rotation_deg']):.3f} deg "
          f"knee_flex={float(metrics['max_corrected_knee_flex_deg']):.3f} deg "
          f"rotations={rotation_error:.3e} roots={root_error:.3e} "
          f"delta={delta_error:.3e} flex={flex_error:.3e} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    from mocap.correction import backend_available
    if not backend_available():
        # Nothing to diff against on this host: the compiled reference is the Windows build.
        print("  skipped: the correction reference runtime is only built for Windows")
        return 0
    rng = np.random.default_rng(97)
    ok = []
    ok.append(run("stance schedule", 36, True, rng))
    ok.append(run("no contacts", 20, False, rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
