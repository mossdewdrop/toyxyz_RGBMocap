"""Export the SAM body decoder + MHR head as one ONNX graph.

The decoder module is the right boundary: it returns the 145-token sequence the
app uses plus the per-layer pose outputs, and its callbacks pull in the MHR head
(needed because KEYPOINT_TOKEN_UPDATE feeds the head back into the tokens).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
OUT = ROOT / "native_engine" / "onnx" / "sam"
INPUT_NAMES = ["token_embedding", "image_embedding", "token_augment", "image_augment"]


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch
    import mocap.flow_sam as flow_sam
    from mocap.flow_sam import build_extractor, extract_tokens

    use_cpu = "--cpu" in sys.argv[1:]
    device = torch.device("cpu") if use_cpu else torch.device("cuda")
    if use_cpu:
        # The precision helper asks CUDA for the compute capability unconditionally.
        torch.cuda.get_device_capability = lambda *_args, **_kwargs: (9, 0)
        print("running capture on CPU", flush=True)

    extractor = build_extractor(device, fast=True, low_memory=False)
    model = extractor.estimator.model
    model.backbone.float()
    model.backbone_dtype = torch.float32
    if "--replace-mhr" in sys.argv[1:]:
        sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
        import mhr_torch
        print("installed plain torch MHR:", mhr_torch.install(model), flush=True)
    if "--functional-head" in sys.argv[1:]:
        sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
        import mhr_head_torch
        print("patched heads:", mhr_head_torch.install(model), flush=True)
    model.eval()
    # Constants captured by the callbacks must not carry autograd state.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for buffer in model.buffers():
        buffer.requires_grad_(False)

    captured = {}
    original = model.decoder.forward

    def patched(*args, **kwargs):
        output = original(*args, **kwargs)
        if not captured:
            captured.update(args=args, kwargs=kwargs, output=output)
        return output

    model.decoder.forward = patched

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, _outputs = extract_tokens(extractor, img, boxes, k, placement=True)
    if not captured:
        raise RuntimeError("decoder was not called")
    model.decoder.forward = original

    args = captured["args"]
    kwargs = captured["kwargs"]
    for key, value in list(kwargs.items()):
        if torch.is_tensor(value):
            kwargs[key] = value.detach()
        elif isinstance(value, dict):
            kwargs[key] = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in value.items()}
    ref_tokens, ref_poses = captured["output"]
    ref_tokens = ref_tokens.detach().float().cpu()
    ref_pose = {key: value.detach().float().cpu() if torch.is_tensor(value) else value
                for key, value in ref_poses[-1].items()}
    print("reference tokens", tuple(ref_tokens.shape), "layers", len(ref_poses), flush=True)
    print("flow body token vs decoder token[0,0]: max %.3e"
          % (token.float()[:1024] - ref_tokens[0, 0]).abs().max(), flush=True)

    class DecoderWrap(torch.nn.Module):
        def __init__(self, owner, kwargs):
            super().__init__()
            # The head lives on the estimator model, not on the decoder module,
            # so the whole owner must be part of the traced module tree.
            self.owner = owner
            self.extra = {key: value for key, value in kwargs.items() if not torch.is_tensor(value)}

        def forward(self, token_embedding, image_embedding, token_augment, image_augment):
            with torch.no_grad():
                tokens, pose_outputs = self.owner.decoder(token_embedding, image_embedding,
                                                          token_augment, image_augment, None,
                                                          **self.extra)
            pose = pose_outputs[-1]
            return tokens, pose["pred_keypoints_3d"], pose["pred_cam_t"]

    wrap = DecoderWrap(model, kwargs).eval()
    inputs = [args[0], args[1], args[2], args[3]]
    with torch.no_grad():
        produced = wrap(*inputs)
    print("wrapper parity vs captured: tokens %.3e kps %.3e cam %.3e" % (
        (produced[0].detach().cpu() - ref_tokens).abs().max(),
        (produced[1].detach().cpu() - ref_pose["pred_keypoints_3d"]).abs().max(),
        (produced[2].detach().cpu() - ref_pose["pred_cam_t"]).abs().max()), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "body_decoder.onnx"
    began = time.time()
    use_dynamo = "--dynamo" in sys.argv[1:]
    torch.onnx.export(wrap, tuple(inputs), str(target), opset_version=17,
                      input_names=INPUT_NAMES,
                      output_names=["pose_tokens", "keypoints3d", "cam_t"],
                      do_constant_folding="--fold" in sys.argv[1:], dynamo=use_dynamo)
    print("exported %.1fs %.1f MB" % (time.time() - began, target.stat().st_size / 1e6), flush=True)

    import onnxruntime as ort
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    got = session.run(None, {name: value.cpu().numpy() for name, value in zip(INPUT_NAMES, inputs)})
    for label, value, expected in zip(("pose_tokens", "keypoints3d", "cam_t"),
                                      got, produced):
        expected = expected.detach().float().cpu().numpy()
        delta = np.abs(value - expected)
        print("%s shape %s max %.3e mean %.3e" % (label, value.shape, delta.max(), delta.mean()),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
