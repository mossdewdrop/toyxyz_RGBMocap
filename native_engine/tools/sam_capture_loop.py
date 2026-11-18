"""Capture the SAM decoder loop from a real frame for the native prototype.

Records the initial token tensors plus, for every layer, the inputs and the
pose outputs, so a from-scratch driver can be compared stage by stage.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
OUT = ROOT / "native_engine" / "data" / "sam_loop"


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

    captured = {}
    original_decoder = model.decoder.forward

    def patched(*args, **kwargs):
        if not captured:
            captured.setdefault("decoder_args", [a.detach().clone() if torch.is_tensor(a) else a
                                                 for a in args])
            captured.setdefault("decoder_kwargs", {k: (v.detach().clone() if torch.is_tensor(v) else v)
                                                   for k, v in kwargs.items()})
        return original_decoder(*args, **kwargs)

    model.decoder.forward = patched

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("cannot read frame")
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    token, outputs = extract_tokens(extractor, image, boxes, k, placement=True)
    model.decoder.forward = original_decoder

    decoder_args = captured["decoder_args"]
    print("decoder positional:", [tuple(a.shape) if torch.is_tensor(a) else type(a).__name__
                                  for a in decoder_args])
    print("decoder kwargs:", {name: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__)
                              for name, v in captured["decoder_kwargs"].items()})
    print("token", tuple(token.shape), float(token[:4].sum()))

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"token": token.detach().cpu()}
    for index, value in enumerate(decoder_args):
        if torch.is_tensor(value):
            payload[f"decoder_arg{index}"] = value.detach().cpu()
    torch.save(payload, OUT / "loop_inputs.pt")
    print("saved", OUT / "loop_inputs.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
