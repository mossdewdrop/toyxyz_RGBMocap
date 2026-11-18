"""Verify the token-init module against a real SAM run."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens
    import sam_token_init

    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    model = extractor.estimator.model

    state = {}
    original_decoder = model.decoder.forward

    def patched(*args, **kwargs):
        if "tokens" not in state:
            state["tokens"] = args[0].detach().clone()
            state["image"] = args[1].detach().clone()
            state["augment"] = args[2].detach().clone()
            state["image_augment"] = args[3].detach().clone() if torch.is_tensor(args[3]) else None
        return original_decoder(*args, **kwargs)

    model.decoder.forward = patched

    original_ray = model.ray_cond_emb.forward

    def patched_ray(image_embeddings, ray_cond):
        if "image_pre" not in state:
            state["image_pre"] = image_embeddings.detach().clone()
        return original_ray(image_embeddings, ray_cond)

    model.ray_cond_emb.forward = patched_ray

    original_fd = model.forward_decoder

    def patched_fd(*args, **kwargs):
        if "ray_cond" not in state:
            batch = kwargs.get("batch") or {}
            state["ray_cond"] = batch["ray_cond"].detach().clone() if "ray_cond" in batch else None
            state["keypoints"] = kwargs.get("keypoints")
            state["condition_info"] = kwargs.get("condition_info")
            state["init_estimate"] = kwargs.get("init_estimate")
            state["prev_estimate"] = kwargs.get("prev_estimate")
        return original_fd(*args, **kwargs)

    model.forward_decoder = patched_fd
    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, _outputs = extract_tokens(extractor, image, boxes, k, placement=True)
    model.decoder.forward = original_decoder
    model.forward_decoder = original_fd
    model.ray_cond_emb.forward = original_ray

    missing = [k for k in ("tokens", "image", "augment", "ray_cond", "keypoints",
                           "condition_info") if state.get(k) is None or k not in state]
    print("captured:", sorted(state), "missing:", missing, flush=True)
    if missing:
        return 1

    shape = lambda v: tuple(v.shape) if torch.is_tensor(v) else type(v).__name__
    for name, value in state.items():
        print("  %s %s" % (name, shape(value)), flush=True)

    module = sam_token_init.TokenInit(model).to(torch.device("cuda")).eval()
    with torch.no_grad():
        tokens, augment, image_features, pose = module(
            state["image_pre"], state["ray_cond"], state["keypoints"], state["init_estimate"],
            state["condition_info"], state["prev_estimate"])
    print("tokens parity %.3e" % float((tokens - state["tokens"]).abs().max()), flush=True)
    print("augment parity %.3e" % float((augment - state["augment"]).abs().max()), flush=True)
    if state["image_augment"] is not None:
        print("image parity %.3e" % float((image_features - state["image"]).abs().max()), flush=True)

    import onnx
    import onnxruntime as ort
    # ONNX has no antialiased bilinear resize; plain resize differs by ~0.3% on tokens.
    import sam_3d_body.models.modules.camera_embed as camera_embed
    original_interpolate = camera_embed.F.interpolate
    def no_antialias(*a, **kw):
        kw["antialias"] = False
        return original_interpolate(*a, **kw)
    camera_embed.F.interpolate = no_antialias
    target = ROOT / "native_engine" / "onnx" / "sam" / "token_init.onnx"
    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, image_embeddings, ray_cond, keypoints, condition_info):
            return self.inner(image_embeddings, ray_cond, keypoints, None, condition_info, None)

    wrapper = Wrap(module)
    args = (state["image_pre"], state["ray_cond"], state["keypoints"], state["condition_info"])
    names = ["image_embeddings", "ray_cond", "keypoints", "condition_info"]
    torch.onnx.export(wrapper.eval(), args, str(target), opset_version=17,
                      input_names=names,
                      output_names=["tokens", "augment", "image_features", "pose"],
                      do_constant_folding=True, dynamo=False)
    camera_embed.F.interpolate = original_interpolate
    model_onnx = onnx.load(str(target), load_external_data=False)
    actual = [i.name for i in model_onnx.graph.input]
    empty = len([n for n in model_onnx.graph.node if any(x == "" for x in n.input)])
    feed = {n: v.detach().cpu().numpy() for n, v in zip(names, args) if torch.is_tensor(v)}
    feed = {n: feed[n] for n in actual}
    produced = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"]).run(None, feed)
    print("token init onnx nodes %d size %.2f MB empty %d inputs %s" % (
        len(model_onnx.graph.node), target.stat().st_size / 1e6, empty, actual), flush=True)
    print("onnx tokens %.3e augment %.3e image %.3e" % (
        float(np.abs(produced[0] - tokens.detach().cpu().numpy()).max()),
        float(np.abs(produced[1] - augment.detach().cpu().numpy()).max()),
        float(np.abs(produced[2] - image_features.detach().cpu().numpy()).max())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
