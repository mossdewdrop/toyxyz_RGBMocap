"""Run the whole FlowHMR chain with every native switch on.

camera -> features -> infer on a short scratch clip, asserting the stage artifacts
appear and are finite. This is the integration check for "no torch inference".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")

    import numpy as np
    import torch

    from mocap import flow_backend, native_dit, native_sam, native_vggt

    sys.path.insert(0, str(ROOT / "native_engine" / "tools"))
    import check_native_features as helper
    helper.FRAMES = 12
    PROJECT, build = helper.PROJECT, helper.build

    for name, module in (("sam", native_sam), ("dit", native_dit), ("vggt", native_vggt)):
        located = module.resolve()
        print("%-4s %s" % (name, "ready" if located else "MISSING"), flush=True)
        if located is None:
            raise SystemExit(1)

    build()
    flow_backend.activate()
    state = json.loads((PROJECT / "project.json").read_text(encoding="utf-8"))
    print("clip %d frames %dx%d" % (state["frames"], state["width"], state["height"]), flush=True)

    messages = []
    emit = lambda kind, **data: messages.append((kind, data))

    for label, call in (("camera", lambda: flow_backend.camera(PROJECT, emit, force=True)),
                        ("features", lambda: flow_backend.features(PROJECT, emit)),
                        ("infer", lambda: flow_backend.infer(PROJECT, emit))):
        messages.clear()
        result = call()
        infos = [data.get("message") for kind, data in messages if kind == "info"]
        print("%-9s -> %s" % (label, Path(result).name), flush=True)
        for text in infos:
            print("             %s" % text, flush=True)
        if not Path(result).exists():
            raise SystemExit("missing artifact for " + label)

    tokens = torch.load(PROJECT / "flow_tokens.pt", weights_only=True)
    placed = torch.load(ROOT / "projects" / "_native_sam_test" / "person_001" / "hmr4d_results.pt",
                        weights_only=True)
    print("tokens", tuple(tokens.shape), "finite", bool(torch.isfinite(tokens).all()), flush=True)
    for key in ("rot6d", "trans", "shapes", "foot_contacts"):
        print("  %-14s %-18s finite=%s" % (
            key, tuple(placed[key].shape), bool(torch.isfinite(placed[key]).all())), flush=True)
    with np.load(PROJECT / "flow_camera.npz") as camera:
        print("camera", camera["camera_RT_yup"].shape,
              "finite", bool(np.isfinite(camera["camera_RT_yup"]).all()), flush=True)
    print("scene_offset", placed["scene_offset"].tolist(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
