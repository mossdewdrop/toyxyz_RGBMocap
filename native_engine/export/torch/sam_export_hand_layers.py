"""Export the SAM hand decoder stack and check whether it can reuse the body MHR."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "onnx" / "sam"
TOKENS, DIM, FEATURES, FEATURE_DIM = 145, 1024, 1024, 1280


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from mocap.flow_sam import build_extractor

    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model
    decoder = model.decoder_hand
    decoder.train(False)

    # Do the body and hand heads share the same MHR weights?
    body_mhr = model.head_pose.mhr.state_dict()
    hand_mhr = model.head_pose_hand.mhr.state_dict()
    same = set(body_mhr) == set(hand_mhr) and all(
        torch.equal(body_mhr[k], hand_mhr[k]) for k in body_mhr)
    print("hand MHR weights identical to body:", same, flush=True)

    body_head = model.head_pose
    hand_head = model.head_pose_hand
    diff = 0.0
    shared = set(body_head.state_dict()) & set(hand_head.state_dict())
    for key in shared:
        a = body_head.state_dict()[key]
        b = hand_head.state_dict()[key]
        if a.numel() == 0 or a.shape != b.shape or not a.is_floating_point():
            continue
        diff = max(diff, float((a - b).abs().max()))
    print("head_pose vs head_pose_hand shared-param max diff %.3e over %d tensors"
          % (diff, len(shared)), flush=True)

    generator = torch.Generator().manual_seed(0)
    token = torch.randn(1, TOKENS, DIM, generator=generator)
    image = torch.randn(1, FEATURES, FEATURE_DIM, generator=generator)
    token_augment = torch.randn(1, TOKENS, DIM, generator=generator)
    image_augment = torch.randn(1, FEATURES, FEATURE_DIM, generator=generator)

    current = token
    for index, layer in enumerate(decoder.layers):
        class Wrap(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, token_in, image_in, token_aug, image_aug):
                out = self.module(token_in, image_in, token_aug, image_aug, None)
                return out[0] if isinstance(out, (tuple, list)) else out

        wrapper = Wrap(layer.eval())
        with torch.no_grad():
            reference = wrapper(current, image, token_augment, image_augment)
        target = OUT / f"hand_decoder_layer{index}.onnx"
        torch.onnx.export(wrapper, (current, image, token_augment, image_augment), str(target),
                          opset_version=17,
                          input_names=["token", "image", "token_augment", "image_augment"],
                          output_names=["token_out"], do_constant_folding=True, dynamo=False)
        graph = onnx.load(str(target), load_external_data=False)
        empty = len([n for n in graph.graph.node if any(x == "" for x in n.input)])
        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        produced = session.run(None, {"token": current.numpy(), "image": image.numpy(),
                                      "token_augment": token_augment.numpy(),
                                      "image_augment": image_augment.numpy()})[0]
        delta = np.abs(produced - reference.detach().numpy()).max()
        print("hand layer%d nodes=%d empty=%d parity=%.2e" % (
            index, len(graph.graph.node), empty, delta), flush=True)
        current = reference

    class NormWrap(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm

        def forward(self, token_in):
            return self.norm(token_in)

    with torch.no_grad():
        reference = NormWrap(decoder.norm_final.eval())(current)
    torch.onnx.export(NormWrap(decoder.norm_final.eval()), (current,), str(OUT / "hand_decoder_norm.onnx"),
                      opset_version=17, input_names=["token"], output_names=["token_out"],
                      do_constant_folding=True, dynamo=False)
    session = ort.InferenceSession(str(OUT / "hand_decoder_norm.onnx"),
                                   providers=["CPUExecutionProvider"])
    produced = session.run(None, {"token": current.numpy()})[0]
    print("hand norm parity %.2e" % np.abs(produced - reference.detach().numpy()).max(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
