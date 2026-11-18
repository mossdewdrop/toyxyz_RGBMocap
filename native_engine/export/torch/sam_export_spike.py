"""SAM 3D Body export spike: ViT backbone to ONNX on a real crop.

Answers the first exportability question with real inputs: does DINOv3 ViT-H
(DINOv3 ViT-H/16+, 512x512) trace and reproduce bit-comparable features?
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
OUT = ROOT / "native_engine" / "onnx" / "sam"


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

    def pre(_module, inputs):
        if "input" not in captured and torch.is_tensor(inputs[0]) and inputs[0].shape[0] == 1:
            captured["input"] = inputs[0].detach().clone()
            captured["output"] = None

    def post(_module, inputs, output):
        if captured.get("output") is None and captured.get("input") is not None:
            captured["output"] = output.detach().clone()

    handles = [model.backbone.register_forward_pre_hook(pre),
               model.backbone.register_forward_hook(post)]

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("cannot read probe frame")
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, _outputs = extract_tokens(extractor, img, boxes, k, placement=True)
    for handle in handles:
        handle.remove()

    x = captured["input"]
    reference = captured["output"].detach().float().cpu()
    print("backbone input", tuple(x.shape), "output", tuple(reference.shape),
          "runtime dtype", captured["input"].dtype, flush=True)

    bf16_only = "--bf16" in sys.argv[1:]
    if bf16_only:
        target = OUT / "backbone_bf16.onnx"
        OUT.mkdir(parents=True, exist_ok=True)

        class Bf16Wrap(torch.nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.backbone = backbone

            def forward(self, images):
                return self.backbone(images)

        began = time.time()
        torch.onnx.export(Bf16Wrap(model.backbone).eval(), (x,), str(target), opset_version=17,
                          input_names=["images"], output_names=["features"],
                          do_constant_folding=True, dynamo=False,
                          dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}})
        print("exported bf16 %.1fs %.1f MB" % (time.time() - began, target.stat().st_size / 1e6), flush=True)
        return 0

    # The app runs the backbone in bfloat16; ORT cannot take bf16 Conv on every
    # EP, so the export target is float32. Recompute a float32 torch reference
    # to separate export error from the precision change.
    model.backbone.float()
    x32 = x.float()
    with torch.no_grad():
        reference32 = model.backbone(x32).float()
    precision_delta = np.abs(reference.numpy() - reference32.cpu().numpy())
    print("bf16 vs fp32 reference: max %.3e mean %.3e" % (precision_delta.max(), precision_delta.mean()),
          flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "backbone.onnx"

    class Wrap(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, images):
            return self.backbone(images)

    began = time.time()
    torch.onnx.export(Wrap(model.backbone).eval(), (x32,), str(target), opset_version=17,
                      input_names=["images"], output_names=["features"],
                      do_constant_folding=True, dynamo=False,
                      dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}})
    print("exported %.1fs %.1f MB" % (time.time() - began, target.stat().st_size / 1e6), flush=True)

    import onnxruntime as ort
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    got = session.run(None, {"images": x32.cpu().numpy()})[0]
    delta = np.abs(got - reference32.cpu().numpy())
    print("export parity (fp32 vs fp32): max %.3e mean %.3e" % (delta.max(), delta.mean()), flush=True)

    for batch in (2, 4):
        sample = np.repeat(x32.cpu().numpy(), batch, axis=0)
        began = time.time()
        out = session.run(None, {"images": sample})[0]
        print("batch %d -> %s in %.1f ms (CPU EP)" % (batch, out.shape, 1000 * (time.time() - began)), flush=True)

    reference32.cpu().numpy().tofile(OUT / "backbone_ref_fp32.bin")
    print("saved reference", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
