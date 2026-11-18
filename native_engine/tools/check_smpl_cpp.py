"""Parity check for the C++ body model forward against `mocap/smpl_numpy.py`.

Both sides consume the same model file and the same random pose, so the published
tensors have to agree to float32 rounding. Runs against SMPL-H and SMPL-X, which
share the forward maths but not the array widths or the vertex count.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "check_smpl.exe"
TOLERANCE = 2e-5


def run_model(name: str, model_path: Path) -> int:
    from mocap import smpl_numpy

    reference = smpl_numpy.Model(model_path)
    generator = np.random.default_rng(0)
    frames, joints = 4, reference.joint_count
    # The reference multiplies the whole shape basis, so the vector must match it.
    shapes = (generator.standard_normal(reference.shapedirs.shape[-1]) * 0.5).astype(np.float32)
    shapes_batch = shapes[None]  # smpl_numpy takes (batch, shapes)
    rot6d = generator.standard_normal((frames, joints, 6)).astype(np.float32)
    axes = rot6d.reshape(frames, joints, 3, 2)
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    trans = generator.standard_normal((frames, 3)).astype(np.float32)

    with tempfile.TemporaryDirectory() as work:
        params = Path(work) / "params.npz"
        output = Path(work) / "out.npz"
        np.savez(params, shapes=shapes, rot6d=axes.reshape(frames, joints, 6), trans=trans)
        result = subprocess.run([str(EXE), "--model", str(model_path), "--params", str(params),
                                 "--out", str(output)], capture_output=True, text=True)
        if result.returncode:
            raise SystemExit("check_smpl failed:\n" + result.stdout + result.stderr)
        print(f"  {name}: " + result.stdout.strip())
        with np.load(output) as data:
            rest_cpp = data["j_shaped"]
            points_cpp = data["keypoints"]
            vertices_cpp = data["vertices"]
            posed_cpp = data["vertices_posed"]

    rotmats = smpl_numpy.rot6d_to_matrix(axes.reshape(frames, joints, 6))
    rest_py = reference.j_shaped(shapes_batch)
    points_py = reference.keypoints(rotmats, shapes_batch, trans)
    vertices_py = reference.vertices(rotmats, shapes_batch, trans)
    posed_py = reference.vertices(rotmats, shapes_batch, trans, pose_blending=True)

    failures = 0
    for label, ours, theirs in (("j_shaped", rest_cpp, rest_py),
                                ("keypoints", points_cpp, points_py),
                                ("vertices", vertices_cpp, vertices_py),
                                ("vertices_posed", posed_cpp, posed_py)):
        if ours.shape != theirs.shape:
            print(f"  {label}: shape {ours.shape} vs {theirs.shape}")
            failures += 1
            continue
        delta = float(np.abs(ours - theirs).max())
        scale = max(1.0, float(np.abs(theirs).max()))
        print(f"  {label}: {ours.shape} max {delta:.3e} "
              f"(relative {delta / scale:.3e})")
        if delta / scale > TOLERANCE:
            failures += 1
    return failures


def main() -> int:
    from mocap.models import BY_KEY

    failures = 0
    for key in ("smplh", "smplx"):
        entry = BY_KEY.get(key)
        if entry is None or not Path(entry.path).is_file():
            print(f"  {key}: model not installed, skipped")
            continue
        failures += run_model(key, Path(entry.path))
    print("OK" if not failures else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
