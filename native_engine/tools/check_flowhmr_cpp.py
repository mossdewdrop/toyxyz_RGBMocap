"""Diff the C++ FlowHMR stage against the Python one.

Two checks share one latent:
  decode-only  python ``native_dit.decode`` vs ``run_flowhmr --decode-only``
  end-to-end   python ``DitService.sample`` + decode vs a full ``run_flowhmr``

The denoiser is the same resident service in both paths, so the end-to-end check
covers the camera conditioning and the framing as well as the decode.

usage: python native_engine/tools/check_flowhmr_cpp.py [--project <dir>] [--gpu]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap import native_dit  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "run_flowhmr.exe"
KEYS = ("rot6d", "shapes", "trans", "root_rot6d", "body_rot6d", "local_joints_positions",
        "foot_contacts", "smooth_root_pos", "pelvis_world")


def compare(title: str, expected: dict, actual: dict) -> float:
    worst = 0.0
    for key in KEYS:
        want = np.asarray(expected[key], np.float32)
        got = np.asarray(actual[key], np.float32)
        if want.shape != got.shape:
            raise SystemExit(f"{title}: {key} shape {got.shape} != {want.shape}")
        error = float(np.abs(want - got).max())
        scale = float(np.abs(want).max()) or 1.0
        worst = max(worst, error)
        print(f"  {key:24s} shape={str(got.shape):18s} max|diff|={error:.3e} "
              f"rel={error / scale:.2e}")
    print(f"  {title}: worst max|diff| = {worst:.3e}")
    return worst


def run(arguments: list[str]) -> None:
    result = subprocess.run([str(EXE)] + arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"run_flowhmr failed ({result.returncode}):\n{result.stderr}")
    print("  " + result.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    parser.add_argument("--gpu", action="store_true")
    options = parser.parse_args()

    project = Path(options.project)
    state = json.loads((project / "project.json").read_text(encoding="utf-8"))
    frames, fps = int(state["frames"]), float(state.get("fps", 30))
    located = native_dit.resolve()
    if located is None:
        raise SystemExit("the native denoiser build, graph or statistics are missing")
    _executable, _model, stats_path = located

    tokens = np.load(project / "flow_tokens.npz")["tokens"].astype(np.float32)
    extrinsics = np.load(project / "flow_camera.npz")["camera_RT_yup"].astype(np.float32)
    if tokens.shape[0] != frames or extrinsics.shape[0] != frames:
        raise SystemExit("cached artifacts do not match project.json")
    feature = tokens.reshape(1, frames, -1)
    rotation = extrinsics.reshape(frames, 4, 4)[:, :3, :3]
    camera_r = (rotation @ rotation[0].T).reshape(1, frames, 9)

    latent = np.random.default_rng(20261113).standard_normal((1, frames, 491), np.float32)
    stats = np.load(stats_path)
    work = Path(tempfile.mkdtemp(prefix="flowhmr_cpp_"))
    latent_path = work / "latent.npz"
    np.savez(latent_path, latent=latent)
    # The denoiser amplifies one ulp of camera conditioning into ~1e-3 of latent,
    # so both paths must read the same bits; the rotation is pinned, not recomputed.
    camera_path = work / "camera_R.npz"
    np.savez(camera_path, camera_R=camera_r)

    print(f"project={project.name} frames={frames} fps={fps:g} work={work}")
    worst = 0.0

    print("decode only")
    reference = native_dit.decode(latent, stats, fps=fps)
    cpp_path = work / "decode_cpp.npz"
    run(["--project", str(project), "--latent", str(latent_path), "--decode-only",
         "--out", str(cpp_path)])
    with np.load(cpp_path) as archive:
        worst = max(worst, compare("decode", reference, {key: archive[key] for key in KEYS}))

    print("end to end (camera conditioning + 20 Euler steps + decode)")
    with native_dit.DitService(_executable, _model, gpu=options.gpu, steps=20) as service:
        sampled = service.sample(latent, feature, camera_r)
    reference = native_dit.decode(sampled, stats, fps=fps)
    full_path = work / "full_cpp.npz"
    sampled_path = work / "sampled_cpp.npz"
    arguments = ["--project", str(project), "--latent", str(latent_path),
                 "--camera-r", str(camera_path), "--steps", "20",
                 "--dump-latent", str(sampled_path), "--out", str(full_path)]
    if options.gpu:
        arguments.append("--gpu")
    run(arguments)
    with np.load(sampled_path) as archive:
        error = float(np.abs(archive["latent"] - sampled).max())
        print(f"  sampled latent: max|diff|={error:.3e}")
        worst = max(worst, error)
    with np.load(full_path) as archive:
        worst = max(worst, compare("full", reference, {key: archive[key] for key in KEYS}))

    print(f"\nworst max|diff| overall = {worst:.3e} (target <= 1e-4)")
    return 0 if worst <= 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
