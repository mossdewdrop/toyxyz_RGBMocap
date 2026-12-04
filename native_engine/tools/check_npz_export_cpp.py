"""What the NPZ deliverable promises, checked against the prediction it came from.

`npz_export` turns a decoded prediction into the neutral archive a research tool or a Blender
script opens: axis-angle poses, the pelvis translation, the body shape and the rate. The archive
is only worth having if its numbers are the motion's, so this re-derives them:

  * the key set and the shapes — `poses (T,52,3)`, `trans (T,3)`, `betas (1,16)`, and the two
    scalar rates;
  * `trans` is the prediction's own translation, element for element;
  * every axis-angle pose rebuilds the matrix the prediction's 6D encoding describes, so the
    conversion is the inverse of `smpl::rot6d_to_matrix` and not merely rotation-shaped;
  * `betas` is the prediction's shape.

Reads the fixture's `flow_prediction.npz`; the recorded take is the one the other checks use.

usage: check.cmd check_npz_export_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "npz_export.exe"
if not EXE.is_file():
    EXE = ROOT / "native_engine" / "build_gpu" / "npz_export"
PREDICTION = ROOT / "projects" / "_native_sam_test" / "person_001" / "flow_prediction.npz"
LIMIT = 2e-5

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def rot6d_to_matrix(values: np.ndarray) -> np.ndarray:
    """The same convention `smpl::rot6d_to_matrix` holds: two columns, the third their cross."""
    first = values[..., [0, 2, 4]]
    second = values[..., [1, 3, 5]]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-12)
    projection = np.sum(first * second, axis=-1, keepdims=True)
    second = second - projection * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-12)
    third = np.cross(first, second)
    return np.stack([first, second, third], axis=-1)


def axis_angle_to_matrix(vector: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    axis = vector / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    skew = np.stack([np.stack([zero, -z, y], axis=-1),
                     np.stack([z, zero, -x], axis=-1),
                     np.stack([-y, x, zero], axis=-1)], axis=-2)
    sine = np.sin(angle)[..., None]
    cosine = np.cos(angle)[..., None]
    identity = np.broadcast_to(np.eye(3), skew.shape)
    return identity + sine * skew + (1.0 - cosine) * (skew @ skew)


def main() -> int:
    if not EXE.is_file():
        print("  skipped: npz_export is not built")
        return 0
    if not PREDICTION.is_file():
        print(f"  skipped: the recorded prediction is absent ({PREDICTION})")
        return 0

    work = Path(tempfile.mkdtemp(prefix="npzcheck_"))
    out = work / "motion.npz"
    result = subprocess.run([str(EXE), "--prediction", str(PREDICTION), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        fail("the export failed: " + (result.stderr or "").strip()[:300])
        print("FAIL")
        return 1
    note((result.stdout or "").strip())

    with np.load(PREDICTION) as prediction, np.load(out) as archive:
        frames = prediction["rot6d"].shape[1]
        joints = prediction["rot6d"].shape[2]
        wanted = {"poses": (frames, joints, 3), "trans": (frames, 3), "betas": (1, 16)}
        for name, shape in wanted.items():
            if name not in archive.files:
                fail(f"the archive has no {name}")
                continue
            if tuple(archive[name].shape) != shape:
                fail(f"{name} is {archive[name].shape}, not {shape}")
            elif archive[name].dtype != np.float32:
                fail(f"{name} is {archive[name].dtype}, not float32")
        for name in ("mocap_framerate", "fps"):
            if name not in archive.files:
                fail(f"the archive has no {name}")
            elif float(archive[name]) != 30.0:
                fail(f"{name} is {float(archive[name])}, not 30")
        if FAILED:
            print("FAIL")
            return 1

        trans_gap = float(np.abs(archive["trans"] - prediction["trans"].reshape(frames, 3)).max())
        if trans_gap > 1e-7:
            fail(f"trans differs from the prediction by {trans_gap:.2e} m")
        else:
            note(f"trans: identical to the prediction (max {trans_gap:.1e} m)")

        betas_gap = float(np.abs(archive["betas"]
                                 - prediction["shapes"].reshape(1, 16)).max())
        if betas_gap > 1e-7:
            fail(f"betas differ from the prediction by {betas_gap:.2e}")
        else:
            note(f"betas: identical to the prediction (max {betas_gap:.1e})")

        rebuilt = axis_angle_to_matrix(archive["poses"].astype(np.float64))
        wanted_matrices = rot6d_to_matrix(prediction["rot6d"].reshape(frames, joints, 6)
                                          .astype(np.float64))
        gap = float(np.abs(rebuilt - wanted_matrices).max())
        if gap > LIMIT:
            fail(f"the axis-angle poses rebuild their matrices to {gap:.2e}, not {LIMIT}")
        else:
            note(f"poses: {frames}x{joints} axis-angle rotations rebuild the prediction's "
                 f"matrices (worst element {gap:.1e})")
        finite = bool(np.isfinite(archive["poses"]).all())
        if not finite:
            fail("the poses hold a non-finite number")

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
