"""Diff the C++ camera maths against `mocap/native_vggt.py`.

Feeds a synthetic pose encoding through both sides, so this covers the quaternion
decode, intrinsic recovery, slerp/linear interpolation and the y-up flip without
needing the service or decoded pixels.

usage: python native_engine/tools/check_vggt_math_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import native_vggt  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "vggt_math.exe"
LIMIT = 1e-5


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="vggt_math_"))
    height, width = 1080, 1920
    rng = np.random.default_rng(20261114)
    cases = ((12, list(range(12)), 12), (4, [0, 3, 7, 11], 12), (1, [5], 12),
             (3, [0, 5, 10], 10))
    worst = 0.0
    for samples, indices, target in cases:
        pose = np.zeros((samples, 9), np.float32)
        pose[:, :3] = rng.normal(0.0, 0.6, (samples, 3)).astype(np.float32)
        quaternion = rng.normal(0.0, 1.0, (samples, 4)).astype(np.float32)
        quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
        pose[:, 3:7] = quaternion
        pose[:, 7] = rng.uniform(0.6, 1.2, samples).astype(np.float32)
        pose[:, 8] = rng.uniform(0.6, 1.2, samples).astype(np.float32)

        input_path = work / f"pose_{samples}_{target}.npz"
        output_path = work / f"camera_{samples}_{target}.npz"
        np.savez(input_path, pose_enc=pose, sample_indices=np.asarray(indices, np.int64))
        result = subprocess.run([str(EXE), "--input", str(input_path), "--height", str(height),
                                 "--width", str(width), "--target", str(target),
                                 "--out", str(output_path)], capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"vggt_math failed:\n{result.stderr}")
        with np.load(output_path) as archive:
            native = {key: archive[key] for key in archive.files}

        extrinsic, intrinsic = native_vggt.decode(pose, (height, width))
        full_extrinsic, full_intrinsic = native_vggt.interpolate(
            extrinsic, intrinsic, indices, target)
        camera_rt = np.tile(np.eye(4, dtype=np.float32), (target, 1, 1))
        camera_rt[:, :3, :4] = full_extrinsic
        expected = {
            "extrinsic": extrinsic,
            "intrinsic": intrinsic,
            "camera_RT": camera_rt,
            "camera_RT_yup": native_vggt.to_yup(camera_rt),
            "K": full_intrinsic,
        }
        print(f"  samples={samples} target={target}")
        for key, reference in expected.items():
            error = float(np.abs(native[key] - reference).max())
            worst = max(worst, error)
            print(f"    {key:14s} shape={str(native[key].shape):16s} max|diff|={error:.3e}")
    print(f"\nworst max|diff| = {worst:.3e} (limit {LIMIT:g})")
    ok = worst <= LIMIT
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
