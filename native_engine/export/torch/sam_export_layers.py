"""Export the SAM decoder stack (6 layers + norm) as separate ONNX graphs.

The keypoint-token update runs between layers, so each layer becomes its own
graph; the driver loops over them. Everything here is verified against torch.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "onnx" / "sam"
TOKENS, DIM = 145, 1024
FEATURES = 1024
FEATURE_DIM = 1280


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
    print("model", type(model).__name__, "decoder", type(getattr(model, "decoder", None)).__name__,
          flush=True)
    decoder = model.decoder
    decoder.train(False)  # its train() override returns None, so eval() would too

    generator = torch.Generator().manual_seed(0)
    token = torch.randn(1, TOKENS, DIM, generator=generator)
    image = torch.randn(1, FEATURES, FEATURE_DIM, generator=generator)
    token_augment = torch.randn(1, TOKENS, DIM, generator=generator)
    image_augment = torch.randn(1, FEATURES, FEATURE_DIM, generator=generator)

    OUT.mkdir(parents=True, exist_ok=True)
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
        target = OUT / f"decoder_layer{index}.onnx"
        began = time.time()
        # `--dynamic` declares the batch dimension symbolic so one graph serves a
        # whole batch of frames instead of exactly one.
        dynamic_axes = None
        if "--dynamic" in sys.argv[1:]:
            dynamic_axes = {"token": {0: "batch"}, "image": {0: "batch"},
                            "token_augment": {0: "batch"},
                            "image_augment": {0: "batch"},
                            "token_out": {0: "batch"}}
        torch.onnx.export(wrapper, (current, image, token_augment, image_augment), str(target),
                          opset_version=17,
                          input_names=["token", "image", "token_augment", "image_augment"],
                          output_names=["token_out"], do_constant_folding=True, dynamo=False,
                          dynamic_axes=dynamic_axes)
        model = onnx.load(str(target), load_external_data=False)
        bad = len([n for n in model.graph.node if any(x == "" for x in n.input)])

        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        produced = session.run(None, {"token": current.numpy(), "image": image.numpy(),
                                      "token_augment": token_augment.numpy(),
                                      "image_augment": image_augment.numpy()})[0]
        delta = np.abs(produced - reference.detach().numpy()).max()
        print(f"layer{index}: nodes={len(model.graph.node)} empty={bad} "
              f"size={target.stat().st_size / 1e6:.1f}MB parity={delta:.2e} "
              f"export={time.time() - began:.0f}s", flush=True)
        current = reference

    # Final normalisation after the last layer.
    class NormWrap(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm

        def forward(self, token_in):
            return self.norm(token_in)

    with torch.no_grad():
        reference = NormWrap(decoder.norm_final.eval())(current)
    torch.onnx.export(NormWrap(decoder.norm_final.eval()), (current,), str(OUT / "decoder_norm.onnx"),
                      opset_version=17, input_names=["token"], output_names=["token_out"],
                      do_constant_folding=True, dynamo=False,
                      dynamic_axes=({"token": {0: "batch"}, "token_out": {0: "batch"}}
                                    if "--dynamic" in sys.argv[1:] else None))
    session = ort.InferenceSession(str(OUT / "decoder_norm.onnx"), providers=["CPUExecutionProvider"])
    produced = session.run(None, {"token": current.numpy()})[0]
    print("norm parity %.2e" % np.abs(produced - reference.detach().numpy()).max(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
