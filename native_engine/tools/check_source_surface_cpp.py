"""Diff the C++ surface sampling against `mocap/source_surface.smplx_endpoints`.

Builds a synthetic registered-surface project (the packed asset layout plus a
frame array) and compares the eight patch directions the two sides produce.

usage: runtime/python.exe native_engine/tools/check_source_surface_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import source_surface  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-9
VERTICES = 10475
FRAME_FLOATS = 1389


def build_project(work: Path, rng: np.random.Generator, count: int) -> None:
    """The packed asset is template, shape blend, pose blend and skinning weights."""
    template = rng.normal(scale=0.3, size=(VERTICES, 3))
    shapes = rng.normal(scale=0.01, size=(20, VERTICES, 3))
    poses = rng.normal(scale=0.002, size=(486, VERTICES, 3))
    weights = rng.random((VERTICES, 55))
    weights /= weights.sum(axis=1, keepdims=True)
    packed = np.concatenate([template.ravel(), shapes.ravel(), poses.ravel(),
                             weights.ravel()]).astype(np.float32)
    np.savez(work / "asset.npz", vertex_count=np.array(VERTICES), packed=packed)

    frames = np.zeros((count, FRAME_FLOATS), np.float32)
    transforms = np.tile(np.eye(4), (count, 55, 1, 1))
    transforms[..., :3, :3] += rng.normal(scale=0.01, size=(count, 55, 3, 3))
    transforms[..., :3, 3] += rng.normal(scale=0.05, size=(count, 55, 3))
    frames[:, :880] = transforms.reshape(count, 880)
    frames[:, 880:1366] = rng.normal(scale=0.01, size=(count, 486))
    frames[:, 1366:1386] = rng.normal(scale=0.5, size=(count, 20))
    frames[:, 1386:] = rng.normal(scale=0.2, size=(count, 3))
    np.save(work / "frames.npy", frames)
    (work / "source_mesh.json").write_text(
        json.dumps({"frames_file": "frames.npy", "asset": "asset.npz"}), encoding="utf-8")


def main() -> int:
    rng = np.random.default_rng(53)
    count = 5
    work = Path(tempfile.mkdtemp(prefix="source_surface_"))
    build_project(work, rng, count)

    expected, sources = source_surface.smplx_endpoints(work, "source", count)
    result = subprocess.run([str(EXE), "--surface", "--input", str(work / "asset.npz"),
                             "--frames", str(work / "frames.npy"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("mixamo_probe failed: " + result.stderr)
    print("  " + result.stdout.strip())
    with np.load(work / "out.npz") as archive:
        got = archive["endpoints"].reshape(count, 8, 4, 3)

    error = float(np.abs(got - expected).max())
    scale = float(np.abs(expected).max())
    print(f"  endpoints: max|diff|={error:.3e} over values up to {scale:.3f}"
          f" -> {'OK' if error <= LIMIT else 'FAIL'}")
    ok = error <= LIMIT
    print(f"  receipts: {len(sources)} sources recorded by the reference")

    # The live export stage samples an already evaluated SMPL-H surface instead.
    surface = rng.normal(scale=0.4, size=(3, 6890, 3)).astype(np.float32)
    np.save(work / "surface.npy", surface)
    native_expected = source_surface.native_endpoints(surface)
    result = subprocess.run([str(EXE), "--surface-native", "--input", str(work / "surface.npy"),
                             "--out", str(work / "native.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("mixamo_probe failed: " + result.stderr)
    print("  " + result.stdout.strip())
    with np.load(work / "native.npz") as archive:
        native_got = archive["endpoints"].reshape(3, 8, 4, 3)
    native_error = float(np.abs(native_got - native_expected).max())
    print(f"  native endpoints: max|diff|={native_error:.3e}"
          f" -> {'OK' if native_error <= LIMIT else 'FAIL'}")
    ok = ok and native_error <= LIMIT

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
