"""End-to-end check of the native camera stage on the scratch project.

Runs `flow_camera` through the C++ service and then through the deployed torch
path, and compares the resulting extrinsics and intrinsics.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"
NATIVE = PROJECT / "flow_camera_native.npz"
TORCH = PROJECT / "flow_camera_torch.npz"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    import numpy as np

    from mocap import flow_backend

    sys.path.insert(0, str(ROOT / "native_engine" / "tools"))
    from check_native_features import build

    build()
    flow_backend.activate()
    state = json.loads((PROJECT / "project.json").read_text(encoding="utf-8"))
    print("project frames", state["frames"], "size", state["width"], state["height"], flush=True)

    messages = []
    emit = lambda kind, **data: messages.append((kind, data))

    os.environ.pop("RGB_MOCAP_NATIVE_VGGT", None)
    flow_backend.camera(PROJECT, emit, force=True)
    NATIVE.unlink(missing_ok=True)
    os.replace(PROJECT / "flow_camera.npz", NATIVE)
    for kind, data in messages:
        if kind == "info":
            print("native:", data.get("message"), flush=True)
    messages.clear()

    os.environ["RGB_MOCAP_NATIVE_VGGT"] = "0"
    flow_backend.camera(PROJECT, emit, force=True)
    TORCH.unlink(missing_ok=True)
    os.replace(PROJECT / "flow_camera.npz", TORCH)
    for kind, data in messages:
        if kind == "info":
            print("torch:", data.get("message"), flush=True)
    os.environ.pop("RGB_MOCAP_NATIVE_VGGT", None)

    with np.load(NATIVE) as mine, np.load(TORCH) as theirs:
        for key in ("camera_RT_yup", "K"):
            delta = np.abs(mine[key] - theirs[key])
            print("%-14s shape %s max %.3e mean %.3e" % (
                key, mine[key].shape, delta.max(), delta.mean()), flush=True)
        print("native keys", sorted(mine.files), flush=True)
        print("torch  keys", sorted(theirs.files), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
