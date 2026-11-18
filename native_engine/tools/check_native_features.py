"""End-to-end check of the native SAM feature stage on a small scratch project.

Builds a three-frame FlowHMR project from the reference clip, runs
`mocap.flow_backend._features` with the native service, and compares the tokens
against the first three rows produced by the torch path's first frame.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "projects" / "_native_features_test" / "gvhmr"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"
FRAMES = 3


def build() -> None:
    import cv2
    import numpy as np

    PROJECT.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(SOURCE / "input.mp4"))
    writer = None
    frames = []
    try:
        for _ in range(FRAMES):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("source clip is too short")
            frames.append(frame)
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(PROJECT / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 30.0, (width, height))
        for frame in frames:
            writer.write(frame)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    tracking = np.load(SOURCE / "tracking.npz")
    boxes = np.repeat(tracking["boxes"][:1], FRAMES, axis=0).astype(np.float32)
    np.savez_compressed(PROJECT / "tracking.npz", boxes=boxes, K=tracking["K"])
    (PROJECT.parent / "project.json").write_text(json.dumps(dict(
        frames=FRAMES, width=width, height=height, fps=30, pipeline=dict(model="flowhmr"),
        people=[dict(folder=PROJECT.name)], flow_options={})), encoding="utf-8")
    (PROJECT / "project.json").write_text(json.dumps(dict(
        frames=FRAMES, width=width, height=height, fps=30, pipeline=dict(model="flowhmr"),
        person_frames=FRAMES, flow_options={})), encoding="utf-8")


def main() -> int:
    import os

    sys.path.insert(0, str(ROOT))
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    import numpy as np
    import torch

    if "--torch" in sys.argv:
        os.environ["RGB_MOCAP_NATIVE_SAM"] = "0"
    from mocap import flow_backend, native_sam
    flow_backend.activate()

    build()
    located = native_sam.resolve()
    if located is None:
        raise RuntimeError("native SAM is not available")
    reference_file = PROJECT / "flow_tokens_torch.pt"
    if "--torch" in sys.argv:
        print("running the torch path for reference", flush=True)
    else:
        print("service:", [str(item) for item in located], flush=True)
    messages = []
    flow_backend._features(PROJECT, lambda kind, **data: messages.append((kind, data)), False)
    for kind, data in messages:
        print(kind, data.get("message", ""), flush=True)

    tokens = torch.load(PROJECT / "flow_tokens.pt", weights_only=True)
    print("tokens", tuple(tokens.shape), "finite", bool(torch.isfinite(tokens).all()),
          flush=True)
    if "--torch" in sys.argv:
        torch.save(tokens, reference_file)
        print("saved torch reference", reference_file, flush=True)
    elif reference_file.exists():
        reference = torch.load(reference_file, weights_only=True)
        for index in range(len(tokens)):
            row = reference[index].float()
            delta = (tokens[index].float() - row).abs()
            cosine = float(torch.dot(tokens[index].float(), row) /
                           (tokens[index].float().norm() * row.norm()))
            print("frame %d native vs torch: max %.3e mean %.6f cos %.6f" % (
                index, float(delta.max()), float(delta.mean()), cosine), flush=True)
    placement = json.loads((PROJECT / "flow_placement.json").read_text(encoding="utf-8"))
    print("anchors", placement["camera_pelvis"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
