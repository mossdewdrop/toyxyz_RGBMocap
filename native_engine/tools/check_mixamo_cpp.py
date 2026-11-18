"""Diff the C++ Mixamo forward kinematics against `mocap/mixamo_rig.fk`.

Builds a rig from the real body hierarchy with synthetic bind positions and
random rotations, then compares joint positions and world rotations.

usage: python native_engine/tools/check_mixamo_cpp.py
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
LIMIT = 1e-9


def main() -> int:
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(11)
    parents = np.asarray(mixamo_rig.BODY_PARENTS, np.int64)
    joints = len(parents)
    rest = rng.normal(scale=30.0, size=(joints, 3))
    # Keep children near their parents so offsets stay plausible.
    for joint in range(1, joints):
        rest[joint] = rest[parents[joint]] + rng.normal(scale=8.0, size=3)
    local = Rotation.random(joints, random_state=1).as_matrix().astype(np.float64)
    root = np.array([1.5, -2.0, 3.25])

    basis = Rotation.random(joints, random_state=2).as_matrix().astype(np.float64)
    # Alignment pairs, including the parallel and antiparallel corners.
    pairs = rng.normal(size=(24, 6))
    pairs[0, 3:] = pairs[0, :3] * 3.0        # parallel
    pairs[1, 3:] = -pairs[1, :3]             # antiparallel
    pairs[2, 3:] = pairs[0, :3]              # exact hit
    pairs[3, :3] = [0.0, 0.0, 0.0]           # zero length falls back to +Y
    work = Path(tempfile.mkdtemp(prefix="mixamo_cpp_"))
    np.savez(work / "rig.npz", parents=parents, rest=rest, root=root,
             local=local.reshape(joints, 9), basis=basis.reshape(joints, 9),
             pairs=pairs)
    result = subprocess.run([str(EXE), "--input", str(work / "rig.npz"),
                             "--out", str(work / "fk.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("mixamo_probe failed: " + result.stderr)
    print("  " + result.stdout.strip())
    with np.load(work / "fk.npz") as archive:
        positions, world = archive["positions"], archive["world"].reshape(joints, 3, 3)
        converted = archive["converted"].reshape(joints, 3, 3)
        matrices = archive["matrices"].reshape(-1, 3, 3)

    rig = {"parents": parents, "rest": rest}
    expected_positions, expected_world = mixamo_rig.fk(rig, root, local)
    position_error = float(np.abs(positions - expected_positions).max())
    world_error = float(np.abs(world - expected_world).max())
    print(f"  positions: max|diff|={position_error:.3e}")
    print(f"  world rotations: max|diff|={world_error:.3e}")

    from mocap import bvh_bind

    expected_converted = bvh_bind.local_frames(local[None], {"basis": basis, "parents": parents})[0]
    converted_error = float(np.abs(converted - expected_converted).max())
    print(f"  export basis change: max|diff|={converted_error:.3e}")

    expected_matrices = np.stack([mixamo_rig.align(a[:3], a[3:]) for a in pairs])
    align_error = float(np.abs(matrices - expected_matrices).max())
    print(f"  align: max|diff|={align_error:.3e} over {len(pairs)} pairs "
          f"(parallel, antiparallel, zero length included)")

    ok = (position_error <= LIMIT and world_error <= LIMIT and converted_error <= LIMIT and
          align_error <= LIMIT)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
