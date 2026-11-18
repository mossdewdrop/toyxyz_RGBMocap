"""End-to-end check: the C++ `export_flow` against the Python export chain.

Both sides get the same synthetic prediction, SMPL-H model and chunking, then the
BVHs are compared as poses (per-joint Euler orders may tie) plus a numeric compare
of the root path.

usage: runtime/python.exe native_engine/tools/check_export_flow_cpp.py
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

from check_mixamo_export_cpp import parse_bvh  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
FPS = 30.0
CHUNK = 64


def synthetic_prediction(rng: np.random.Generator, frames: int) -> dict:
    from scipy.spatial.transform import Rotation

    angles = Rotation.random(52, random_state=int(rng.integers(1 << 30))).as_rotvec()
    local = np.empty((frames, 52, 3, 3), np.float32)
    for frame in range(frames):
        angles = angles + rng.normal(scale=0.02, size=(52, 3))
        local[frame] = Rotation.from_rotvec(angles).as_matrix()
    from mocap import smpl_numpy

    rot6d = smpl_numpy.matrix_to_rot6d(local).astype(np.float32)
    shapes = (rng.normal(scale=0.3, size=(1, 1, 16))).astype(np.float32)
    trans = np.cumsum(rng.normal(scale=0.01, size=(1, frames, 3)), axis=1).astype(np.float32)
    return dict(rot6d=rot6d.reshape(1, frames, 52, 6), shapes=shapes, trans=trans,
                local=local.astype(np.float64))


def python_chain(model_path: Path, prediction: dict) -> Path:
    """The same steps `mocap/flow_export.prepare` takes, without the bookkeeping."""
    from mocap import smpl_numpy
    from mocap.flow_export import target_rig
    from mocap.mixamo_rig import fk
    from mocap.source_animation import fit, temporal_halo
    from mocap.source_bvh import write_bvh
    from mocap.source_surface import native_endpoints
    from scipy.spatial.transform import Rotation

    mesh = smpl_numpy.Model(model_path)
    shape = np.asarray(prediction["shapes"], np.float32).reshape(1, 16)
    neutral = np.tile(np.eye(3), (1, mesh.joint_count, 1, 1))
    origin = np.zeros((1, 3))
    rest = mesh.keypoints(neutral, shape, origin)[0]
    template = mesh.vertices(neutral, shape, origin)[0]
    rig, mapping = target_rig(rest, template, mesh.weights)

    matrices = smpl_numpy.rot6d_to_matrix(prediction["rot6d"][0])
    trans = prediction["trans"][0]
    frames = len(matrices)
    surface = np.empty((frames, 6890, 3), np.float32)
    for at in range(0, frames, 8):
        finish = min(frames, at + 8)
        surface[at:finish] = mesh.vertices(matrices[at:finish], shape, trans[at:finish])
    endpoints = native_endpoints(surface)

    roots = np.empty((frames, 3), np.float64)
    locals_out = np.empty((frames, 52, 3, 3), np.float64)
    halo = temporal_halo(FPS)
    for first in range(0, frames, CHUNK):
        end = min(frames, first + CHUNK)
        begin = max(0, first - halo)
        stop = min(frames, end + halo)
        joints = mesh.keypoints(matrices[begin:stop], shape, trans[begin:stop])
        local_native = Rotation.from_matrix(matrices[begin:stop].reshape(-1, 3, 3)) \
            .as_matrix().reshape(-1, 52, 3, 3)
        world_native = local_native.copy()
        for joint, parent in enumerate(mesh.parents.tolist()):
            if parent >= 0:
                world_native[:, joint] = world_native[:, parent] @ world_native[:, joint]
        local, posed, world = fit(rig, joints[:, 0], world_native[:, :22], joints[:, :22],
                                  surface_endpoints=endpoints[begin:stop], fps=FPS)
        for joint in range(22, 52):
            parent = rig["parents"][joint]
            world[:, joint] = world_native[:, mapping[joint]]
            local[:, joint] = world[:, parent].swapaxes(-1, -2) @ world[:, joint]
        posed, world = fk(rig, joints[:, 0], local)
        core = slice(first - begin, end - begin)
        local = local[core]
        joints = joints[core]
        locals_out[first:end] = local
        roots[first:end] = joints[:, 0]
    work = Path(tempfile.mkdtemp(prefix="export_flow_python_"))
    write_bvh(work / "python.bvh", rig, roots, locals_out, FPS)
    return work / "python.bvh"


def main() -> int:
    from mocap.models import BY_KEY

    model_path = Path(BY_KEY["smplh"].path)
    rng = np.random.default_rng(67)
    frames = 20
    prediction = synthetic_prediction(rng, frames)
    work = Path(tempfile.mkdtemp(prefix="export_flow_"))
    np.savez(work / "prediction.npz", rot6d=prediction["rot6d"], shapes=prediction["shapes"],
             trans=prediction["trans"])
    result = subprocess.run([str(EXE), "--model", str(model_path),
                             "--prediction", str(work / "prediction.npz"),
                             "--out", str(work / "cpp.bvh"), "--chunk", str(CHUNK)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("export_flow failed:\n" + result.stdout + result.stderr)
    print("  " + result.stdout.strip().replace("\n", "\n  "))

    expected = python_chain(model_path, prediction)
    left = parse_bvh(work / "cpp.bvh")
    right = parse_bvh(expected)
    ok = True
    if left[0] != right[0]:
        print("  FAIL - joint names differ")
        ok = False
    offset_error = float(np.abs(np.asarray(left[1]) - np.asarray(right[1])).max())
    end_error = float(np.abs(np.asarray(left[2]) - np.asarray(right[2])).max())
    print(f"  offsets max|diff|={offset_error:.3e}, leaf offsets max|diff|={end_error:.3e}")
    if offset_error > 1e-9:
        print("  FAIL - hierarchy offsets differ")
        ok = False
    if end_error > 1e-9:
        print("  FAIL - leaf offsets differ")
        ok = False
    different = sum(1 for a, b in zip(left[3], right[3]) if a != b)
    error = float(np.abs(left[4] - right[4]).max())
    print(f"  {len(left[0])} joints, {left[4].shape[0]} frames, "
          f"{different} joint(s) chose another equally valid order, "
          f"pose max|diff|={error:.3e} -> {'OK' if ok and error <= 1e-6 else 'FAIL'}")
    ok = ok and error <= 1e-6
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
