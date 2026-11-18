"""Export the hand-branch token initialisation graph (batch of two hands)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
OUT = ROOT / "native_engine" / "onnx" / "sam"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import onnx
    import torch
    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)

    from mocap.flow_sam import build_extractor
    import sam_token_init

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    # Imported only now: build_extractor registers the sam_3d_body package path.
    import sam_3d_body.models.modules.camera_embed as camera_embed

    model = extractor.estimator.model
    module = sam_token_init.TokenInit(model, hand=True)

    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, image_embeddings, ray_cond, condition_info):
            # The initial keypoint prompt is a constant; tracing it as an input
            # makes the prompt block come out one token too long.
            prompt = torch.zeros(image_embeddings.shape[0], 1, 3,
                                 dtype=image_embeddings.dtype, device=image_embeddings.device)
            return self.inner(image_embeddings, ray_cond, prompt, None, condition_info, None)

    generator = torch.Generator().manual_seed(0)
    args = (torch.randn(2, 1280, 32, 32, generator=generator),
            torch.randn(2, 2, 512, 512, generator=generator),
            torch.randn(2, 3, generator=generator))
    names = ["image_embeddings", "ray_cond", "condition_info"]

    with torch.no_grad():
        reference = Wrap(module)(*args)
    print("tokens", tuple(reference[0].shape), "augment", tuple(reference[1].shape), flush=True)

    original = camera_embed.F.interpolate

    def no_antialias(*call_args, **kwargs):
        kwargs["antialias"] = False
        return original(*call_args, **kwargs)

    camera_embed.F.interpolate = no_antialias
    target = OUT / "hand_token_init.onnx"
    torch.onnx.export(Wrap(module), args, str(target), opset_version=17, input_names=names,
                      output_names=["tokens", "augment", "image_features", "pose"],
                      do_constant_folding=True, dynamo=False,
                      dynamic_axes={name: {0: "b"} for name in names})
    camera_embed.F.interpolate = original

    graph = onnx.load(str(target), load_external_data=False).graph
    print("%s nodes=%d empty=%d" % (
        target.name, len(graph.node),
        len([n for n in graph.node if any(x == "" for x in n.input)])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
