"""Probe SAM 3D Body on one real frame: tokens, anchors, and module boundaries.

Records what each sub-module receives so the ONNX export spike can replay it.
Run with the shared runtime; the flow overlay must be activated before any
numpy/torch import so the overlay's versions win.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
OUT = ROOT / "native_engine" / "data"


def _clone(value, torch):
    if torch.is_tensor(value):
        return value.detach().to("cpu")
    if isinstance(value, (tuple, list)):
        return type(value)(_clone(v, torch) for v in value)
    if isinstance(value, dict):
        return {k: _clone(v, torch) for k, v in value.items()}
    return value


def _describe(value, torch):
    if torch.is_tensor(value):
        return tuple(value.shape)
    if isinstance(value, (tuple, list)):
        return [_describe(v, torch) for v in value]
    if isinstance(value, dict):
        return {k: _describe(v, torch) for k, v in value.items()}
    return type(value).__name__


class Recorder:
    def __init__(self, name, module, torch):
        self.name = name
        self.torch = torch
        self.calls = []
        self.times = []
        self.started = None
        self.pre = module.register_forward_pre_hook(self._pre)
        self.handle = module.register_forward_hook(self._hook)

    def _pre(self, _module, _inputs):
        self.started = time.perf_counter()

    def _hook(self, _module, inputs, output):
        if self.started is not None:
            self.times.append(time.perf_counter() - self.started)
        self.calls.append(dict(inputs=_describe(inputs, self.torch),
                               output=_describe(output, self.torch)))

    def close(self):
        self.handle.remove()
        self.pre.remove()


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens

    print("building fast SAM extractor", flush=True)
    began = time.time()
    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    print("built in %.1fs" % (time.time() - began), flush=True)

    model = extractor.estimator.model
    recorders = [Recorder("backbone", model.backbone, torch),
                 Recorder("decoder", model.decoder, torch),
                 Recorder("decoder_hand", model.decoder_hand, torch)]

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("cannot read probe frame")
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    print("frame", img.shape, "box", np.round(boxes.numpy(), 1), flush=True)

    extract_tokens(extractor, img, boxes, k, placement=True)  # CUDA warmup
    totals = []
    for _ in range(3):
        for recorder in recorders:
            recorder.times.clear()
            recorder.calls.clear()
        began = time.perf_counter()
        token, outputs = extract_tokens(extractor, img, boxes, k, placement=True)
        totals.append(time.perf_counter() - began)
    print("per-frame total s:", [round(t, 3) for t in totals], flush=True)
    for recorder in recorders:
        count = len(recorder.times)
        mean_ms = 1000.0 * sum(recorder.times) / max(1, count)
        print(f"{recorder.name}: {count} call(s), mean {mean_ms:.1f} ms", flush=True)

    print("token head", [round(float(v), 5) for v in token[:6]], flush=True)
    person = outputs[0]
    pelvis = person["pred_keypoints_3d"][[9, 10]].mean(0) + person["pred_cam_t"]
    print("pelvis anchor", np.round(np.asarray(pelvis), 4).tolist(), flush=True)
    for recorder in recorders:
        for call in recorder.calls[:2]:
            print(f"   {recorder.name} in ", call["inputs"], flush=True)
            print(f"   {recorder.name} out", call["output"], flush=True)
        recorder.close()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"token": token.detach().cpu(),
                "pelvis": torch.as_tensor(np.asarray(pelvis)),
                "boxes": boxes, "k": k}, OUT / "sam_probe_reference.pt")

    # The app keeps the backbone in bfloat16, which ONNX Runtime cannot load.
    # Measure what a float32 backbone would change in the final tokens.
    token_bf16 = token.detach().float().cpu()
    model.backbone.float()
    model.backbone_dtype = torch.float32
    token32, _ = extract_tokens(extractor, img, boxes, k, placement=True)
    token32 = token32.detach().float().cpu()
    delta = (token_bf16 - token32).abs()
    cosine = torch.nn.functional.cosine_similarity(token_bf16[None], token32[None]).item()
    print("token bf16 vs fp32: max %.4f mean %.5f cosine %.6f" % (delta.max(), delta.mean(), cosine),
          flush=True)
    print("token head fp32", [round(float(v), 5) for v in token32[:6]], flush=True)
    torch.save({"token_bf16": token_bf16, "token_fp32": token32}, OUT / "sam_probe_token_dtypes.pt")
    print("saved reference", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
