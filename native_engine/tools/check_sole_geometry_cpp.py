"""Diff the C++ sole probes against `mocap.correction.SoleGeometry`.

Needs torch and smplx, so run it with the ExMR runtime:
    runtime_exmr/python.exe native_engine/tools/check_sole_geometry_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "sole_probe.exe"
MODEL = ROOT / "models" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
LIMIT = 1e-5  # metres; the model stores float32, the maths runs in double

try:
    import smplx
    import torch
    from mocap.correction import SoleGeometry  # noqa: F401
except ImportError as problem:
    smplx = torch = SoleGeometry = None
    UNAVAILABLE = f"{problem.name} is not installed"
else:
    UNAVAILABLE = ""


def build(rng: np.random.Generator, frames: int):
    wobble = rng.normal(scale=0.10, size=(frames, 22, 3))
    rotation = torch.from_numpy(wobble.reshape(-1, 3)).double()
    quats = torch.nn.functional.normalize(rotation, dim=1).numpy()
    # torch quaternions are wxyz already for `from_rotvec`; use scipy instead.
    from scipy.spatial.transform import Rotation
    quats = Rotation.from_rotvec(wobble.reshape(-1, 3)).as_quat().reshape(frames, 22, 4)
    quats = quats[..., [3, 0, 1, 2]]
    steps = np.arange(frames)
    roots = np.stack([0.03 * np.sin(steps * 0.2), np.full(frames, 0.9),
                      0.02 * steps / max(1, frames)], axis=1)
    return np.ascontiguousarray(roots, np.float32), np.ascontiguousarray(quats, np.float32)


def run(name: str, frames: int, betas: np.ndarray, rng: np.random.Generator) -> bool:
    roots, quats = build(rng, frames)
    work = Path(tempfile.mkdtemp(prefix="sole_"))
    np.savez(work / "take.npz", betas=betas, roots=roots, quats=quats)
    process = subprocess.run([str(EXE), "--model", str(MODEL), "--input", str(work / "take.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: sole_probe failed: {process.stderr}")
    print("  " + process.stdout.strip())
    with np.load(work / "out.npz") as archive:
        probes = archive["probes"].reshape(frames, 4, 3)
        palm = archive["palm"]
        rest = archive["rest"]

    body = smplx.SMPLX(str(MODEL), gender="neutral", num_pca_comps=12, flat_hand_mean=False,
                       batch_size=1).eval()
    geometry = SoleGeometry(body, torch.from_numpy(betas.astype(np.float32)))
    expected, _ = geometry.sample(roots.astype(np.float64), quats.astype(np.float64))
    probe_error = float(np.abs(probes - expected).max())
    palm_error = float(np.abs(palm - geometry.palm_offsets).max())
    rest_error = float(np.abs(rest - geometry.rest[:22]).max())
    ok = max(probe_error, palm_error, rest_error) <= LIMIT
    print(f"  {name}: frames={frames} groups={probes.shape[1]} "
          f"height={expected[..., 1].min():.4f}..{expected[..., 1].max():.4f} "
          f"probes={probe_error:.3e} palm={palm_error:.3e} rest={rest_error:.3e} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    if SoleGeometry is None:
        print(f"  skipped: {UNAVAILABLE}; needs the ExMR runtime")
        return 0
    if not EXE.is_file() or not MODEL.is_file():
        print("  skipped: sole_probe or the SMPL-X model is not in this tree")
        return 0
    rng = np.random.default_rng(149)
    ok = []
    ok.append(run("neutral shape", 6, np.zeros(10, np.float32), rng))
    ok.append(run("random shape", 8, rng.normal(scale=0.6, size=10).astype(np.float32), rng))
    ok.append(run("single frame", 1, np.zeros(10, np.float32), rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
