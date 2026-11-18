"""Diff the browser preview surface against `mocap/smpl_numpy.py`.

usage: runtime/python.exe native_engine/tools/check_export_mesh_cpp.py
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_correct_flow_cpp import synthetic_prediction  # noqa: E402
from mocap import smpl_numpy  # noqa: E402
from mocap.models import BY_KEY  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "export_mesh.exe"
MODEL = Path(BY_KEY["smplh"].path)


def case(name: str, frames: int, seed: int) -> bool:
    rng = np.random.default_rng(seed)
    prediction = synthetic_prediction(rng, frames)
    work = Path(tempfile.mkdtemp(prefix="export_mesh_"))
    np.savez(work / "motion.npz", **prediction)
    process = subprocess.run([str(EXE), "--model", str(MODEL),
                              "--prediction", str(work / "motion.npz"), "--out", str(work)],
                             capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: export_mesh failed: {process.stderr}")
    for line in process.stdout.strip().splitlines():
        print("  " + line)

    metadata = json.loads((work / "motion_mesh.json").read_text(encoding="utf-8"))
    vertices = np.fromfile(work / metadata["vertices"], dtype=np.float32)
    triangles = np.fromfile(work / metadata["triangles"], dtype=np.uint32)

    reference = smpl_numpy.Model(MODEL)
    rotmats = smpl_numpy.rot6d_to_matrix(prediction["rot6d"][0])
    shapes = np.tile(prediction["shapes"].reshape(1, 16), (frames, 1))
    trans = prediction["trans"][0]
    expected = reference.vertices(rotmats, shapes, trans)
    surface = vertices.reshape(frames, metadata["vertex_count"], 3)
    vertex_error = float(np.abs(surface - expected).max())
    faces_ok = np.array_equal(triangles.reshape(-1, 3), reference.faces)
    source = (work / "motion.npz").stat()
    metadata_ok = (metadata["frames"] == frames
                   and metadata["vertex_count"] == expected.shape[1]
                   and metadata["triangle_count"] == len(reference.faces)
                   and metadata["source"] == [source.st_size, source.st_mtime_ns])
    ok = vertex_error <= 1e-5 and faces_ok and metadata_ok
    print(f"  {name}: frames={frames} vertices={vertex_error:.3e} faces={faces_ok} "
          f"metadata={metadata_ok} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ok = []
    ok.append(case("single frame", 1, 41))
    ok.append(case("short take", 12, 42))
    ok.append(case("longer take", 33, 43))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
