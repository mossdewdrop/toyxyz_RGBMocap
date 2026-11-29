"""Check the camera sampling policy the Camera / Sampling control writes.

The original lets the operator pick a static camera, automatic sampling or an
explicit interval; the interval controls the camera solve only. This drives the
C++ stage with each choice and reads back what it wrote.

usage: check.cmd check_camera_policy_cpp.py [--gpu]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "flowhmr_project.exe"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"


def run(project: Path, interval: int | None, gpu: bool,
        vram_limit: int | None = None) -> tuple[int, str]:
    arguments = [str(EXE), "--project", str(project), "--camera-only"]
    if gpu:
        arguments.append("--gpu")
    if interval is not None:
        arguments.extend(["--interval", str(interval)])
    environment = dict(os.environ)
    if vram_limit is not None:
        environment["RGB_MOCAP_GPU_MEM_LIMIT"] = str(vram_limit)
    else:
        environment.pop("RGB_MOCAP_GPU_MEM_LIMIT", None)
    result = subprocess.run(arguments, capture_output=True, text=True, env=environment)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    options = parser.parse_args()
    if not EXE.is_file():
        print("  skipped: flowhmr_project is not built")
        return 0
    if not (PROJECT / "tracking.npz").is_file():
        print("  skipped: the recorded project has no tracking")
        return 0
    gpu = options.gpu or not options.cpu
    work = Path(tempfile.mkdtemp(prefix="camera_policy_"))
    ok = []

    def prepare(name: str) -> Path:
        folder = work / name
        shutil.copytree(PROJECT, folder)
        # The recorded fixture keeps its tracking at the root; the stage looks in
        # the person folder, so the copy gets the layout a run produces.
        person = folder / "people" / "person_0001"
        person.mkdir(parents=True, exist_ok=True)
        if not (person / "tracking.npz").is_file():
            shutil.copyfile(folder / "tracking.npz", person / "tracking.npz")
        (folder / "flow_camera.npz").unlink(missing_ok=True)
        return folder

    # Static: the pose is the identity and the focal follows the frame size.
    folder = prepare("static")
    code, text = run(folder, -1, gpu)
    camera = np.load(folder / "flow_camera.npz") if code == 0 else None
    manifest = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    frames = int(manifest["frames"])
    focal = float(np.hypot(manifest["width"], manifest["height"]))
    static_ok = (code == 0 and camera is not None
                 and camera["camera_RT"].shape == (frames, 4, 4)
                 and float(np.abs(camera["camera_RT"] - np.eye(4)).max()) == 0.0
                 and float(np.abs(camera["K"][0][0, 0] - focal)) <= 1e-3
                 and float(np.abs(camera["K"][0][0, 2] - manifest["width"] / 2)) <= 1e-3
                 and "static camera" in text)
    ok.append(static_ok)
    print(f"  static camera: {frames} frames, focal={focal:.1f} -> "
          f"{'OK' if static_ok else 'FAIL'}")

    # An explicit interval samples the camera and fills every frame back in.
    folder = prepare("every30")
    code, text = run(folder, 30, gpu)
    sampled = None
    if code == 0:
        camera = np.load(folder / "flow_camera.npz")
        sampled = camera["camera_RT"].shape[0]
    interval_ok = code == 0 and sampled == frames and "2 views solved" in text
    ok.append(interval_ok)
    print(f"  every 30 frames: {text.strip().splitlines()[-1] if text.strip() else 'no output'}"
          f" -> {'OK' if interval_ok else 'FAIL'}")

    # The automatic policy keeps one view per frame for a short clip.
    folder = prepare("auto")
    code, text = run(folder, None, gpu)
    auto_ok = code == 0 and f"{frames} views solved" in text
    ok.append(auto_ok)
    print(f"  automatic: {text.strip().splitlines()[-1] if text.strip() else 'no output'}"
          f" -> {'OK' if auto_ok else 'FAIL'}")

    # A tight VRAM budget lowers the view count the automatic policy may sample.
    folder = prepare("budget")
    code, text = run(folder, None, gpu, vram_limit=6 * 1024 ** 3)
    fits = code == 0 and "fit this card" in text
    # The stage prints its residency plan first, which has parentheses of its own.
    match = re.search(r"sampling \((\d+) views", text)
    views = int(match.group(1)) if fits and match else 99
    budget_ok = fits and views <= 8
    ok.append(budget_ok)
    print(f"  tight VRAM budget: "
          f"{[line for line in text.splitlines() if 'fit this card' in line][:1] or ['no output']}"
          f" -> {'OK' if budget_ok else 'FAIL'}")
    if not fits:
        # The stage exited nonzero, which is not a policy verdict: a 6 GiB simulated budget on an
        # 8 GiB card that already has the desktop's ~2 GiB on it leaves too little to allocate.
        # Measured 2026-11-29: the same check passes alone and failed in a suite run with 2065 MiB
        # held by other processes. Say which it was instead of leaving a bare FAIL.
        print("    the stage did not run: " +
              (" | ".join(text.strip().splitlines()[-3:]) or "no output"))

    # The project's saved choice is what a run without a flag uses.
    folder = prepare("saved")
    state = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    state["flow_options"] = {"camera_interval": -1}
    (folder / "project.json").write_text(json.dumps(state), encoding="utf-8")
    code, text = run(folder, None, gpu)
    saved_ok = code == 0 and "static camera" in text
    ok.append(saved_ok)
    print(f"  saved choice: {'static' if saved_ok else 'ignored'} -> "
          f"{'OK' if saved_ok else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
