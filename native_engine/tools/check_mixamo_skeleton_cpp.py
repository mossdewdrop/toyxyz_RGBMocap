"""Diff the C++ Mixamo skeleton fit against `mocap/mixamo_rig.skeleton`.

Feeds the same rest poses to both sides and compares every field the reference
returns: fitted positions, leaf ends, hinge alignment frames, names, parents and
the hand-scale factor. Also covers the per-actor hand branch (`source_joints`)
and its SMPL-X fingertip override.

usage: runtime/python.exe native_engine/tools/check_mixamo_skeleton_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import mixamo_rig  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-12          # every operation runs in double on both sides
F32_LIMIT = 1e-6       # numpy takes those two finger lengths in float32


def human_rest(rng: np.random.Generator) -> np.ndarray:
    """A crude standing figure: plausible limb lengths, deliberately crooked."""
    forward = np.array([0.0, 0.0, 1.0])
    side = np.array([1.0, 0.0, 0.0])
    rest = np.zeros((22, 3))
    rest[3] = rest[0] + [0.0, 0.09, 0.01]
    rest[6] = rest[3] + [0.01, 0.10, -0.02]
    rest[9] = rest[6] + [-0.01, 0.09, -0.01]
    rest[12] = rest[9] + [0.0, 0.10, -0.02]
    rest[15] = rest[12] + [0.01, 0.16, 0.03]
    rest[13] = rest[9] + [0.06, 0.05, -0.01]
    rest[14] = rest[9] + [-0.06, 0.05, -0.01]
    rest[16] = rest[13] + [0.11, 0.01, -0.02]
    rest[17] = rest[14] + [-0.11, 0.01, -0.02]
    rest[18] = rest[16] + [0.24, -0.01, 0.0]
    rest[19] = rest[17] + [-0.24, -0.01, 0.0]
    rest[20] = rest[18] + [0.22, 0.0, 0.01]
    rest[21] = rest[19] + [-0.22, 0.0, 0.01]
    rest[1] = rest[0] + [0.09, -0.05, 0.0]
    rest[2] = rest[0] + [-0.09, -0.05, 0.0]
    rest[4] = rest[1] + [0.01, -0.40, 0.02]
    rest[5] = rest[2] + [-0.01, -0.40, 0.02]
    rest[7] = rest[4] + [0.0, -0.38, -0.03]
    rest[8] = rest[5] + [0.0, -0.38, -0.03]
    rest[10] = rest[7] + [0.0, -0.02, 0.14]
    rest[11] = rest[8] + [0.0, -0.02, 0.14]
    scale = rng.uniform(0.85, 1.15, size=(22, 1))
    return rest * scale + rng.normal(scale=0.004, size=(22, 3))


def anatomy_joints(rng: np.random.Generator, rest: np.ndarray, count: int) -> np.ndarray:
    """SMPL-X style 55/81-joint list: body prefix, then hands, then fingertips."""
    joints = np.zeros((count, 3))
    joints[:22] = rest
    for index in range(22, count):
        parent = 20 if index < 45 else 21
        joints[index] = joints[(index - 1) if index not in (22, 45) else parent] + \
            rng.normal(scale=0.025, size=3)
    return joints


def compare(case: str, rest: np.ndarray, joints, anchors: bool, tolerance: float) -> float:
    work = Path(tempfile.mkdtemp(prefix="mixamo_skeleton_"))
    payload = {"source_rest": rest, "source_anchors": np.array([bool(anchors)])}
    if joints is not None:
        payload["source_joints"] = joints
    np.savez(work / "rest.npz", **payload)
    result = subprocess.run([str(EXE), "--skeleton", "--input", str(work / "rest.npz"),
                             "--out", str(work / "skeleton.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{case}: mixamo_probe failed: {result.stderr}")

    expected = mixamo_rig.skeleton(rest, joints, source_anchors=anchors)
    with np.load(work / "skeleton.npz") as archive:
        got = {name: archive[name] for name in archive.files}
    names = got["names"].item().split("\n")

    worst = 0.0
    detail = []
    for label, actual, reference in (
            ("rest", got["rest"], expected["rest"]),
            ("ends", got["ends"], expected["ends"]),
            ("alignment", got["alignment"], expected["alignment"].reshape(22, 9))):
        error = float(np.abs(actual - reference).max())
        worst = max(worst, error)
        detail.append(f"{label}={error:.3e}")
    error = abs(float(got["scale"]) - float(expected["scale"]))
    worst = max(worst, error)
    detail.append(f"scale={error:.3e}")
    identical = (names == expected["names"]
                 and np.array_equal(got["parents"], expected["parents"]))
    if not identical:
        worst = float("inf")
        mismatched = [index for index, (a, b) in enumerate(zip(names, expected["names"])) if a != b]
        detail.append(f"names/parents differ at {mismatched[:5]}")
    print(f"  {case}: " + " ".join(detail) +
          f" -> {'OK' if worst <= tolerance else 'FAIL'}")
    return worst <= tolerance


def compare_source_rig(case: str, rest: np.ndarray, joints, anchors: bool,
                       tolerance: float) -> bool:
    """The animation rig rewrites the fitted rest from the registered pivots.

    The live pipeline hands over the model's float32 joints, so the case does the
    same; the reference then rounds those differences to float32.
    """
    from mocap.source_animation import source_rig

    work = Path(tempfile.mkdtemp(prefix="mixamo_source_rig_"))
    payload = {"source_rest": rest, "source_anchors": np.array([bool(anchors)])}
    if joints is not None:
        payload["source_joints"] = joints
    np.savez(work / "rest.npz", **payload)
    result = subprocess.run([str(EXE), "--source-rig", "--input", str(work / "rest.npz"),
                             "--out", str(work / "rig.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{case}: mixamo_probe failed: {result.stderr}")

    expected = source_rig(mixamo_rig.skeleton(rest, joints, source_anchors=anchors), rest)
    with np.load(work / "rig.npz") as archive:
        got = {name: archive[name] for name in archive.files}
    names = got["names"].item().split("\n")

    worst = 0.0
    detail = []
    for label, actual, reference in (
            ("rest", got["rest"], expected["rest"]),
            ("ends", got["ends"], expected["ends"]),
            ("alignment", got["alignment"], expected["alignment"].reshape(22, 9))):
        error = float(np.abs(actual - reference).max())
        worst = max(worst, error)
        detail.append(f"{label}={error:.3e}")
    error = abs(float(got["scale"]) - float(expected["scale"]))
    worst = max(worst, error)
    detail.append(f"scale={error:.3e}")
    if names != expected["names"] or not np.array_equal(got["parents"], expected["parents"]):
        worst = float("inf")
        detail.append("names/parents differ")
    ok = worst <= tolerance
    print(f"  {case}: " + " ".join(detail) + f" -> {'OK' if ok else 'FAIL'}")
    return ok


def compare_target_rig(rest: np.ndarray, vertices: np.ndarray, skin: np.ndarray,
                       tolerance: float) -> bool:
    """The export rig adds finger pivots, surface tips and the head envelope."""
    from mocap.flow_export import target_rig

    rest = np.asarray(rest, np.float32)
    vertices = np.asarray(vertices, np.float32)
    skin = np.asarray(skin, np.float32)

    work = Path(tempfile.mkdtemp(prefix="mixamo_target_rig_"))
    np.savez(work / "in.npz", source_rest=rest[:22], joints=rest, vertices=vertices, skin=skin)
    result = subprocess.run([str(EXE), "--target-rig", "--input", str(work / "in.npz"),
                             "--out", str(work / "rig.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("mixamo_probe failed: " + result.stderr)

    expected, mapping = target_rig(rest, vertices, skin)
    with np.load(work / "rig.npz") as archive:
        got = {name: archive[name] for name in archive.files}
    worst = 0.0
    detail = []
    for label, actual, reference in (
            ("rest", got["rest"], expected["rest"]),
            ("ends", got["ends"], expected["ends"]),
            ("alignment", got["alignment"], expected["alignment"].reshape(22, 9))):
        error = float(np.abs(actual - reference).max())
        worst = max(worst, error)
        detail.append(f"{label}={error:.3e}")
    if not np.array_equal(got["mapping"], mapping):
        worst = float("inf")
        detail.append("finger mapping differs")
    if got["names"].item().split("\n") != expected["names"]:
        worst = float("inf")
        detail.append("names differ")
    ok = worst <= tolerance
    print("  target rig: " + " ".join(detail) + f" -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(7)
    rest = human_rest(rng)
    cases = (
        ("rest only", rest, None, False, LIMIT),
        ("source anchors", rest, None, True, LIMIT),
        ("hands 55 joints", rest, anatomy_joints(rng, rest, 55), True, LIMIT),
        ("fingertips 81 joints", rest, anatomy_joints(rng, rest, 81), True, LIMIT),
        # numpy takes the two finger chord lengths in the source's own precision,
        # so a float32 anatomy list lands ~1e-9 away from double arithmetic here.
        ("float32 anatomy", rest.astype(np.float32),
         anatomy_joints(rng, rest, 55).astype(np.float32), True, F32_LIMIT),
    )
    ok = all([compare(*case) for case in cases])
    ok = all([compare_source_rig("source rig: " + case[0], case[1], case[2], case[3],
                                 case[4]) for case in cases]) and ok
    # Surface-driven export rig: random envelope, with a head region for the tip.
    fitted = mixamo_rig.skeleton(rest, anatomy_joints(np.random.default_rng(3), rest, 55),
                                 source_anchors=True)
    vertices = rng.normal(scale=0.4, size=(6890, 3))
    vertices[:40, 1] = 1.6  # the highest vertices belong to the head envelope
    skin = rng.random((6890, 52))
    skin[:40, 15] = 1.0
    ok = compare_target_rig(np.asarray(fitted["rest"], np.float64), vertices, skin, LIMIT) and ok
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
