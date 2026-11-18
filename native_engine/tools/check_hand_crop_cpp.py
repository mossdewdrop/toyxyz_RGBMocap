"""Diff the C++ HaMeR crop helpers against `mocap.native_hamer`.

Three pieces are compared: the aspect expansion (exact), the normalised hand
patch (bilinear resampling; OpenCV's warpAffine rounds through fixed point, so a
couple of grey levels are allowed) and the rotation smoothing with its SO(3)
projection (LAPACK SVD against a Jacobi eigendecomposition, so a small tolerance).

usage: check.cmd check_hand_crop_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "hand_crop_probe.exe"
PATCH_LIMIT = 0.05      # normalised units; 0.05 is about three grey levels
PATCH_MEAN_LIMIT = 0.01
ROTATION_LIMIT = 5e-6


def run(mode: str, archive: Path, out: Path, extra=None):
    command = [str(EXE), mode, str(archive), str(out)] + (extra or [])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{mode}: hand_crop_probe failed: {result.stderr}")
    with np.load(out) as data:
        return {name: data[name] for name in data.files}


def main() -> int:
    if not EXE.is_file():
        print("  skipped: hand_crop_probe is not built")
        return 0
    try:
        from mocap import native_hamer
        import cv2  # noqa: F401  the reference crops with OpenCV
    except ImportError as problem:
        print(f"  skipped: the reference helpers are unavailable ({problem.name})")
        return 0

    work = Path(tempfile.mkdtemp(prefix="hand_crop_"))
    rng = np.random.default_rng(23)
    ok = []

    # --- aspect expansion ---------------------------------------------------
    sizes = np.abs(rng.normal(scale=40.0, size=(12, 2))) + 4.0
    source = work / "sizes.npz"
    np.savez(source, sizes=sizes)
    native = run("expand", source, work / "sizes_out.npz")["sizes"]
    expected = np.stack([native_hamer.expand_to_aspect(tuple(row), native_hamer.CROP_ASPECT)
                         for row in sizes])
    difference = float(np.abs(native - expected).max())
    expand_ok = difference <= 1e-12
    ok.append(expand_ok)
    print(f"  aspect expansion: max|diff|={difference:.3e} -> {'OK' if expand_ok else 'FAIL'}")

    # --- hand patch ---------------------------------------------------------
    height, width = 180, 320
    # A smooth frame with light grain: white noise would only measure how the two
    # implementations round a random gradient.
    yy, xx = np.mgrid[0:height, 0:width]
    frame = np.stack([
        128.0 + 100.0 * np.sin(xx / 23.0) * np.cos(yy / 17.0),
        128.0 + 90.0 * np.cos((xx + yy) / 31.0),
        128.0 + 80.0 * np.sin((xx - yy) / 19.0),
    ], axis=-1)
    frame = np.clip(np.rint(frame + rng.normal(scale=2.0, size=frame.shape)), 0, 255)
    frame = frame.astype(np.uint8)
    for side, label in ((0, "left"), (1, "right")):
        box = np.array([100.0, 60.0, 160.0, 130.0], dtype=np.float64) + rng.normal(scale=3.0, size=4)
        np.savez(work / "patch.npz", frame=frame, box=box, side=np.array(side, dtype=np.int64))
        produced = run("patch", work / "patch.npz", work / "patch_out.npz")["patch"]
        reference = native_hamer.prepare_crop(frame, box, side)
        if produced.shape != reference.shape:
            ok.append(False)
            print(f"  {label} patch: shape {produced.shape} vs {reference.shape} -> FAIL")
            continue
        residual = np.abs(produced - reference)
        difference = float(residual.max())
        mean = float(residual.mean())
        patch_ok = difference <= PATCH_LIMIT and mean <= PATCH_MEAN_LIMIT
        ok.append(patch_ok)
        print(f"  {label} patch: shape={produced.shape} max|diff|={difference:.3e} "
              f"mean={mean:.3e} (limits {PATCH_LIMIT}/{PATCH_MEAN_LIMIT}) -> "
              f"{'OK' if patch_ok else 'FAIL'}")

    # --- rotation smoothing -------------------------------------------------
    from scipy.spatial.transform import Rotation

    count = 14
    wobble = rng.normal(scale=0.25, size=(count, 3))
    rotations = Rotation.from_rotvec(wobble).as_matrix().astype(np.float32)
    np.savez(work / "rotations.npz", rotations=rotations)
    produced = run("smooth", work / "rotations.npz", work / "rotations_out.npz")["rotations"]
    reference = native_hamer.smooth_rotations(rotations, sigma=1.0)
    difference = float(np.abs(produced - reference).max())
    smooth_ok = difference <= ROTATION_LIMIT
    ok.append(smooth_ok)
    print(f"  rotation smoothing: max|diff|={difference:.3e} (limit {ROTATION_LIMIT}) -> "
          f"{'OK' if smooth_ok else 'FAIL'}")
    orthonormal = float(np.abs(np.einsum("nji,njk->nik", produced, produced) - np.eye(3)).max())
    rotation_ok = orthonormal <= 1e-5
    ok.append(rotation_ok)
    print(f"  projected back onto SO(3): max|R^T R - I|={orthonormal:.3e} -> "
          f"{'OK' if rotation_ok else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
