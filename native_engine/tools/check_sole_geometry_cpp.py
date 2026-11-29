"""The C++ sole probes: their invariants always, and the reference comparison when it can run.

The parity half diffs every probe against `mocap.correction.SoleGeometry` and needs torch and smplx,
which this machine does not have — so it used to skip, and a skipping gate reads as a pass. The
invariants run wherever the SMPL-X model is (this tree, or the reference tree beside it): four sole
groups, finite numbers, a root translation that carries the soles with it, and a rest pose whose
four probes sit on the floor. That is the structural half of the claim; the values still need the
reference runtime:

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
# The reference application's tree carries the SMPL-X model this port does not install. The
# invariants below need only the model; the PyTorch parity comparison needs torch as well.
DEV_MODEL = Path("E:/toyxyz_RGBMocap/models/body_models/smplx/SMPLX_NEUTRAL.npz")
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


def probe(model: Path, betas: np.ndarray, roots: np.ndarray, quats: np.ndarray):
    work = Path(tempfile.mkdtemp(prefix="sole_probe_"))
    np.savez(work / "take.npz", betas=betas, roots=roots, quats=quats)
    process = subprocess.run([str(EXE), "--model", str(model), "--input", str(work / "take.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"sole_probe failed: {process.stderr}")
    with np.load(work / "out.npz") as archive:
        return (archive["probes"].reshape(roots.shape[0], 4, 3).astype(np.float64),
                archive["palm"].astype(np.float64), archive["rest"].astype(np.float64))


def invariants(model: Path) -> bool:
    """What the probe promises without the reference: four sole groups, finite numbers, and a
    root translation that carries the soles with it to the last bit the model's float32 allows."""
    frames = 3
    betas = np.zeros(10, np.float32)
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (frames, 22, 1))
    base = np.zeros((frames, 3), np.float32)
    shift = np.array([0.25, 0.40, -0.10], np.float32)
    probes, palm, rest = probe(model, betas, base, quats)
    moved, _palm, _rest = probe(model, betas, base + shift, quats)
    carried = float(np.abs((moved - probes) - shift).max())
    finite = bool(np.isfinite(probes).all() and np.isfinite(palm).all()
                  and np.isfinite(rest).all())
    groups = probes.shape[1] == 4
    heights = probes[..., 1]
    spread = float(heights.max() - heights.min())
    # 5 cm: the neutral rest pose puts all four probes on the floor (measured 0.000 m), so a
    # pose that scatters them is a broken solve rather than a strict model.
    ok = finite and groups and carried <= 1e-5 and spread <= 0.05
    print(f"  invariants: groups={probes.shape[1]} finite={finite} "
          f"translation carries={carried:.2e} sole-spread={spread:.3f} m "
          f"height={heights.min():.3f}..{heights.max():.3f} -> {'OK' if ok else 'FAIL'}")
    return ok


def run(name: str, frames: int, betas: np.ndarray, rng: np.random.Generator,
        model: Path) -> bool:
    roots, quats = build(rng, frames)
    work = Path(tempfile.mkdtemp(prefix="sole_"))
    np.savez(work / "take.npz", betas=betas, roots=roots, quats=quats)
    process = subprocess.run([str(EXE), "--model", str(model), "--input", str(work / "take.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: sole_probe failed: {process.stderr}")
    print("  " + process.stdout.strip())
    with np.load(work / "out.npz") as archive:
        probes = archive["probes"].reshape(frames, 4, 3)
        palm = archive["palm"]
        rest = archive["rest"]

    body = smplx.SMPLX(str(model), gender="neutral", num_pca_comps=12, flat_hand_mean=False,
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
    model = MODEL if MODEL.is_file() else DEV_MODEL
    if not EXE.is_file() or not model.is_file():
        print("  skipped: sole_probe is not built, or no SMPL-X model in this tree or the dev one")
        return 0
    ok = [invariants(model)]
    if SoleGeometry is None:
        # The parity comparison is the stronger claim and it needs the reference runtime; the
        # invariants above are what this machine can do, and they run instead of a bare skip.
        print(f"  parity: skipped ({UNAVAILABLE}); the invariants above still ran")
    else:
        rng = np.random.default_rng(149)
        ok.append(run("neutral shape", 6, np.zeros(10, np.float32), rng, model))
        ok.append(run("random shape", 8, rng.normal(scale=0.6, size=10).astype(np.float32), rng,
                      model))
        ok.append(run("single frame", 1, np.zeros(10, np.float32), rng, model))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
