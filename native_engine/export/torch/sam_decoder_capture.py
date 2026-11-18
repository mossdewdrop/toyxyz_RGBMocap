"""Capture the exact forward_decoder call so it can be exported as one graph.

Step 1 of the SAM decoder spike: record arguments, batch contents and return
structure for the body decoder on a real frame.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"


def describe(value, torch, depth=0):
    if torch.is_tensor(value):
        return f"tensor{tuple(value.shape)}:{value.dtype}"
    if isinstance(value, dict):
        inner = ", ".join(f"{k}={describe(v, torch, depth + 1)}" for k, v in list(value.items())[:20])
        return "{" + inner + "}"
    if isinstance(value, (list, tuple)) and depth < 2:
        return "[" + ", ".join(describe(v, torch, depth + 1) for v in value[:4]) + f"] len={len(value)}"
    return f"{type(value).__name__}={value!r}"[:80]


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens

    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    model = extractor.estimator.model
    model.backbone.float()
    model.backbone_dtype = torch.float32

    calls = []

    original = model.decoder.forward

    def patched(*args, **kwargs):
        output = original(*args, **kwargs)
        calls.append(dict(args=args, kwargs=kwargs, output=output))
        return output

    model.decoder.forward = patched

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    began = time.time()
    token, outputs = extract_tokens(extractor, img, boxes, k, placement=True)
    print("extract %.2fs token %s" % (time.time() - began, tuple(token.shape)), flush=True)
    print("decoder calls:", len(calls), flush=True)

    for index, call in enumerate(calls):
        print(f"--- call {index} ---", flush=True)
        print("  positional:", [describe(a, torch) for a in call["args"]], flush=True)
        for name, value in call["kwargs"].items():
            print(f"  kw {name}: {describe(value, torch)}", flush=True)
        output = call["output"]
        print("  output:", describe(output, torch, depth=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
