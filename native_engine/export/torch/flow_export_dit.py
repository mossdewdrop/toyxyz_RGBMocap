"""Export one FlowHMR denoiser step to ONNX and compare it with torch.

The sampler is a fixed-step Euler loop, so only the network step needs to be a
graph: the C++ driver integrates 20 steps itself. The dense narrowband mask is
built inside the graph from the sequence length, which is what the non-batched
attention path already does.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "onnx" / "flow"

FRAMES = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--frames"), 24))
DYNAMIC = "--dynamic" in sys.argv


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnx
    import torch

    # ORT has no EyeLike kernel; the refiner only needs an identity mask, which
    # an arange comparison expresses with ops every provider supports.
    torch_eye = torch.eye

    def eye_via_arange(size, dtype=None, device=None):
        index = torch.arange(size, device=device)
        return (index[:, None] == index[None, :]).to(dtype or torch.bool)

    torch.eye = eye_via_arange

    # ORT 1.20 has no Where kernel for bool tensors; the refiner's mask selection
    # is equivalent to (cond & a) | (~cond & b).
    torch_where = torch.where

    def where_bool_safe(cond, first, second):
        if torch.is_tensor(first) and torch.is_tensor(second) and \
                first.dtype == torch.bool and second.dtype == torch.bool:
            return (cond & first) | (~cond & second)
        return torch_where(cond, first, second)

    torch.where = where_bool_safe

    from flowhmr.pipeline.v2m_inference import build_pipeline, load_yaml
    from mocap.models import BY_KEY

    config = load_yaml(str(BY_KEY["flow_config"].path))
    config["network_module_args"].update(attention_backend="original")
    pipeline = build_pipeline(config, device="cpu", ckpt=str(BY_KEY["flowhmr"].path),
                              validation_steps=20)
    pipeline.eval()
    net = pipeline.motion_transformer
    print("pred_type", pipeline.pred_type, "steps", pipeline.validation_steps, flush=True)

    generator = torch.Generator().manual_seed(0)
    frames = FRAMES

    class Step(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def forward(self, x, feature, camera_R, vtxt, timesteps, x_mask, ctxt_mask):
            return self.owner(
                x=x, ctxt_input={"feature": feature, "camera_R": camera_R},
                vtxt_input=vtxt, timesteps=timesteps,
                x_mask_temporal=x_mask, ctxt_mask_temporal=ctxt_mask)

    step = Step(net).eval()
    x = torch.randn(1, frames, 491, generator=generator)
    feature = torch.randn(1, frames, 3072, generator=generator)
    camera_R = torch.randn(1, frames, 9, generator=generator)
    vtxt = torch.zeros(1, 1, 768)
    timesteps = torch.tensor([0.35])
    x_mask = torch.ones(1, frames, dtype=torch.bool)
    ctxt_mask = torch.ones(1, frames, dtype=torch.bool)

    with torch.no_grad():
        expected = step(x, feature, camera_R, vtxt, timesteps, x_mask, ctxt_mask)
    print("reference", tuple(expected.shape), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "denoise_step.onnx"
    axes = {"x": {1: "t"}, "feature": {1: "t"}, "camera_R": {1: "t"},
            "x_mask": {1: "t"}, "ctxt_mask": {1: "t"}, "velocity": {1: "t"}} if DYNAMIC else None
    with torch.no_grad():
        torch.onnx.export(step, (x, feature, camera_R, vtxt, timesteps, x_mask, ctxt_mask),
                          str(target), opset_version=17,
                          input_names=["x", "feature", "camera_R", "vtxt", "timesteps",
                                       "x_mask", "ctxt_mask"],
                          output_names=["velocity"], do_constant_folding=True, dynamo=False,
                          dynamic_axes=axes)
    model = onnx.load(str(target), load_external_data=False)
    graph = model.graph
    empty = [n.name for n in graph.node if any(value == "" for value in n.input)]
    print("%s nodes=%d empty=%d %s size=%.1f MB" % (
        target.name, len(graph.node), len(empty), empty[:6],
        target.stat().st_size / 1e6), flush=True)
    for value in graph.input:
        print(" input", value.name,
              [d.dim_value or d.dim_param for d in value.type.tensor_type.shape.dim])

    import onnxruntime as ort
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    got = session.run(None, {"x": x.numpy(), "feature": feature.numpy(),
                             "camera_R": camera_R.numpy(), "vtxt": vtxt.numpy(),
                             "timesteps": timesteps.numpy(), "x_mask": x_mask.numpy(),
                             "ctxt_mask": ctxt_mask.numpy()})[0]
    delta = np.abs(got - expected.numpy())
    print("onnx vs torch: max %.3e mean %.6e" % (delta.max(), delta.mean()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
