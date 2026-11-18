"""Probe: can the VGGT-Omega camera network be exported to ONNX?

The camera stage is the last torch inference in the FlowHMR chain. This exports
only the network (pose encoding), leaving `encoding_to_camera`, the sampling
interpolation and the Y-up conversion to numpy.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "onnx" / "flow"
FRAMES = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--frames"), 4))
# The reference resizes so the longest side is 512 and rounds the other to a
# patch multiple: a 1920x1080 clip feeds 288x512, so both axes must be dynamic.
HEIGHT = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--height"), 288))
WIDTH = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--width"), 512))


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import torch

    from flowhmr.utils.runtime_vggt_camera import DEFAULT_VGGT_OMEGA_CKPT
    from vggt_omega.models import VGGTOmega

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    # autocast=False keeps the aggregator in fp32: the deployed model runs it in
    # bf16 and ORT has no bf16 Conv kernel, the same wall the SAM backbone hit.
    model = VGGTOmega(enable_depth=False, autocast=False).eval()
    state = torch.load(DEFAULT_VGGT_OMEGA_CKPT, map_location="cpu")
    state = {key: value for key, value in state.items()
             if not key.startswith("dense_head.")}
    model.load_state_dict(state)
    model = model.to(device)
    print("parameters %.2f B" % (sum(p.numel() for p in model.parameters()) / 1e9), flush=True)
    # The checkpoint is bfloat16; ORT has no bf16 Conv kernel, so export in fp32.
    dtype = next(model.parameters()).dtype
    print("checkpoint dtype", dtype, flush=True)
    model = model.float()

    class Camera(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def forward(self, images):
            return self.owner(images)["pose_enc"]

    wrapped = Camera(model).eval()
    images = torch.randn(1, FRAMES, 3, HEIGHT, WIDTH, device=device)
    with torch.no_grad():
        expected = wrapped(images)
    print("pose_enc", tuple(expected.shape), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "vggt_pose_enc.onnx"
    with torch.no_grad():
        torch.onnx.export(wrapped, (images,), str(target), opset_version=17,
                          input_names=["images"], output_names=["pose_enc"],
                          do_constant_folding=True, dynamo=False,
                          dynamic_axes={"images": {1: "frames", 3: "height", 4: "width"},
                                        "pose_enc": {1: "frames"}})
    import onnx

    model_proto = onnx.load(str(target), load_external_data=False)
    graph = model_proto.graph
    empty = [n.name for n in graph.node if any(value == "" for value in n.input)]
    print("%s nodes=%d empty=%d size=%.0f MB" % (
        target.name, len(graph.node), len(empty), target.stat().st_size / 1e6), flush=True)
    if empty:
        print("empty:", empty[:8], flush=True)

    if "--compare" not in sys.argv:
        print("skipping the CPU comparison; validate with the C++ service on GPU", flush=True)
        return 0

    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" \
        else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(target), providers=providers)
    print("session loaded; running 1.1B fp32 on CPU takes several minutes", flush=True)
    got = session.run(None, {"images": images.cpu().numpy()})[0]
    reference = expected.detach().float().cpu().numpy()
    delta = np.abs(got - reference)
    print("onnx vs torch: max %.3e mean %.3e (scale %.2f)" % (
        delta.max(), delta.mean(), float(np.abs(reference).max())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
