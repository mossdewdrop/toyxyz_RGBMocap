"""Diff the C++ retarget (`from_source`, `constrain_hinges`) against Python.

Every case feeds identical world rotations to `mocap/mixamo_rig.py` and to
`mixamo_probe`, then compares the local rotations, the world rotations and the
joint positions the reference returns. The rig rest is handed over as float64 so
the comparison isolates the retarget maths; one extra case keeps the float32
storage the reference really uses and shows the rounding it costs.

usage: runtime/python.exe native_engine/tools/check_mixamo_retarget_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mocap import mixamo_rig  # noqa: E402
from check_mixamo_skeleton_cpp import anatomy_joints, human_rest  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-9        # rotation matrices and positions, as the plan requires
STORED_LIMIT = 1e-6  # the same run with the rig's real float32 rest


def build_rig(rest: np.ndarray, dtype=np.float64) -> dict:
    anatomy = anatomy_joints(np.random.default_rng(3), rest, 55)
    rig = mixamo_rig.skeleton(rest, anatomy, source_anchors=True)
    rig = dict(rig)
    rig["rest"] = rig["rest"].astype(dtype)
    return rig


def world_sequence(rng, frames: int, smooth: bool) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    if not smooth:
        return Rotation.random(frames * 22, random_state=int(rng.integers(1 << 30))) \
            .as_matrix().reshape(frames, 22, 3, 3)
    angles = Rotation.random(22, random_state=int(rng.integers(1 << 30))).as_rotvec()
    out = np.empty((frames, 22, 3, 3))
    for frame in range(frames):
        angles = angles + rng.normal(scale=0.03, size=(22, 3))
        out[frame] = Rotation.from_rotvec(angles).as_matrix()
    return out


def root_sequence(rng, frames: int) -> np.ndarray:
    steps = rng.normal(scale=0.01, size=(frames, 3))
    return np.cumsum(steps, axis=0)


def probe(mode: str, payload: dict) -> dict:
    work = Path(tempfile.mkdtemp(prefix="mixamo_retarget_"))
    np.savez(work / "in.npz", **payload)
    result = subprocess.run([str(EXE), mode, "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{mode}: mixamo_probe failed: {result.stderr}")
    with np.load(work / "out.npz") as archive:
        return {name: archive[name] for name in archive.files}


def report(case: str, got: dict, expected: tuple, frames: int, tolerance: float) -> bool:
    local, points, absolute = expected
    errors = {
        "local": float(np.abs(got["local"].reshape(frames, 52, 3, 3) - local).max()),
        "absolute": float(np.abs(got["absolute"].reshape(frames, 52, 3, 3) - absolute).max()),
        "points": float(np.abs(got["points"].reshape(frames, 52, 3) - points).max()),
    }
    worst = max(errors.values())
    print(f"  {case}: " + " ".join(f"{k}={v:.3e}" for k, v in errors.items()) +
          f" -> {'OK' if worst <= tolerance else 'FAIL'}")
    return worst <= tolerance


def rig_payload(rig: dict) -> dict:
    return {"rest": np.asarray(rig["rest"], np.float64),
            "parents": np.asarray(rig["parents"], np.int64),
            "alignment": np.asarray(rig["alignment"], np.float64).reshape(22, 9)}


def from_source_case(name: str, rig: dict, root: np.ndarray, world: np.ndarray,
                     constrain: bool, tolerance: float = LIMIT, landmarks=None,
                     anatomical_legs=False, anatomical_arms=False) -> bool:
    frames = len(root)
    payload = rig_payload(rig)
    payload.update(root=root, world=world.reshape(frames, 22, 9),
                   constrain=np.array([constrain]))
    payload["anatomical_legs"] = np.array([anatomical_legs])
    payload["anatomical_arms"] = np.array([anatomical_arms])
    if landmarks is not None:
        payload["landmarks"] = landmarks.reshape(frames, 22, 3)
    got = probe("--from-source", payload)
    expected = mixamo_rig.from_source(rig, root, world, constrain=constrain,
                                      landmarks=landmarks, anatomical_legs=anatomical_legs,
                                      anatomical_arms=anatomical_arms)
    return report(name, got, expected, frames, tolerance)


def constrain_case(name: str, rig: dict, root: np.ndarray, world: np.ndarray,
                   tolerance: float = LIMIT, leg_poles=None, arm_poles=None,
                   preserve_arms=False) -> bool:
    frames = len(root)
    local0, points0, absolute0 = mixamo_rig.from_source(rig, root, world, constrain=False)
    payload = rig_payload(rig)
    payload.update(root=root, absolute=absolute0.reshape(frames, 52, 9),
                   points=points0.reshape(frames, 52, 3),
                   preserve_arms=np.array([preserve_arms]))
    if leg_poles is not None:
        payload["leg_poles"] = leg_poles.reshape(frames, 2, 3)
    if arm_poles is not None:
        payload["arm_poles"] = arm_poles.reshape(frames, 2, 3)
    got = probe("--constrain", payload)
    expected = mixamo_rig.constrain_hinges(rig, root, points0, absolute0, landmarks=None,
                                           leg_poles=leg_poles, arm_poles=arm_poles,
                                           preserve_arms=preserve_arms)
    return report(name, got, expected, frames, tolerance)


def main() -> int:
    rng = np.random.default_rng(19)
    rest = human_rest(rng)
    rig = build_rig(rest)
    frames = 14
    smooth = world_sequence(rng, frames, smooth=True)
    jumpy = world_sequence(rng, frames, smooth=False)
    root = root_sequence(rng, frames)
    ok = []

    ok.append(from_source_case("unconstrained smooth", rig, root, smooth, False))
    ok.append(from_source_case("unconstrained jumpy", rig, root, jumpy, False))
    ok.append(from_source_case("constrained smooth", rig, root, smooth, True))
    ok.append(from_source_case("constrained jumpy", rig, root, jumpy, True))
    ok.append(from_source_case("anatomical poles", rig, root, smooth, True,
                               anatomical_legs=True, anatomical_arms=True))

    # Observed landmarks differ from the skeleton the solver keeps.
    _, base_points, _ = mixamo_rig.from_source(rig, root, smooth, constrain=False)
    landmarks = base_points[:, :22] + rng.normal(scale=0.004, size=(frames, 22, 3))
    ok.append(from_source_case("landmarks", rig, root, smooth, True, landmarks=landmarks))

    leg_poles = rng.normal(size=(frames, 2, 3))
    leg_poles /= np.linalg.norm(leg_poles, axis=2, keepdims=True)
    arm_poles = rng.normal(size=(frames, 2, 3))
    arm_poles /= np.linalg.norm(arm_poles, axis=2, keepdims=True)
    ok.append(constrain_case("explicit poles", rig, root, smooth,
                             leg_poles=leg_poles, arm_poles=arm_poles))
    ok.append(constrain_case("preserve arms", rig, root, jumpy, leg_poles=leg_poles,
                             preserve_arms=True))

    # Leg pole transport.
    reference = np.empty((frames, 2, 2, 3))
    direction = rng.normal(size=(frames, 2, 3))
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    normal = rng.normal(size=(frames, 2, 3))
    reference[:, :, 0] = direction
    reference[:, :, 1] = normal
    _, points0, _ = mixamo_rig.from_source(rig, root, smooth, constrain=False)
    got = probe("--transport", {"points": points0.reshape(frames, 52, 3),
                                "reference": reference})
    expected = mixamo_rig.transport_leg_poles(reference, points0)
    error = float(np.abs(got["transported"] - expected).max())
    print(f"  leg pole transport: max|diff|={error:.3e} -> {'OK' if error <= LIMIT else 'FAIL'}")
    ok.append(error <= LIMIT)

    # As stored: the reference keeps rest/ends as float32, so the double path here
    # differs by the rounding of each rest offset.
    stored = build_rig(rest, np.float32)
    ok.append(from_source_case("float32 rig, constrained", stored, root, smooth, True,
                               tolerance=STORED_LIMIT))

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
