"""Export HaMeR's hand-pose network to ONNX.

The FlowHMR HaMeR pass reads exactly one thing from the network: `hand_pose`, the
15 per-joint rotation matrices of a right hand (left hands are mirrored). That is
the ViT backbone plus the transformer decoder head -- no MANO forward, no betas,
no renderer -- so the graph is self-contained and can run without torch.

The export runs in the pinned ExMR runtime (torch 3.12); parity is checked with
ONNX Runtime from `.pylibs` in the 3.10 runtime, which is why this script writes a
reference tensor next to the model instead of verifying in-process.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TARGET = ROOT / "native_engine" / "onnx" / "hamer" / "hand_pose.onnx"
PARITY = ROOT / "native_engine" / "data" / "hamer_parity.npz"
HEIGHT, WIDTH = 256, 192  # 256 crop minus HaMeR's 32 px side bars
BATCH = 2


def main() -> int:
    from mocap.runtime_registry import activate

    activate(ROOT, "exmr")

    import numpy as np
    import torch

    from mocap import exmr_backend
    from mocap.models import BY_KEY

    root, weights = exmr_backend.activate()
    exmr_backend.prepare_mano(root, weights)
    from exmr.preprocessing.hand_features import HamerHandFeatures

    wrapper = HamerHandFeatures(weights / "hamer", fp16=False, batch_size=1, num_workers=0)
    hamer = wrapper.model.eval().to("cpu")
    print("loaded", BY_KEY["hand_hamer"].path.name, flush=True)

    # torch 2.8's ONNX symbolic for torch.cross emits a slice with no axes, which
    # the exporter cannot convert. Same maths, written as explicit components.
    from hamer.models.heads import mano_head as head_module

    def export_rot6d_to_rotmat(x):
        x = x.reshape(-1, 2, 3).permute(0, 2, 1).contiguous()
        a1, a2 = x[:, :, 0], x[:, :, 1]
        b1 = torch.nn.functional.normalize(a1)
        b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1)
        b3 = torch.stack((b1[:, 1] * b2[:, 2] - b1[:, 2] * b2[:, 1],
                          b1[:, 2] * b2[:, 0] - b1[:, 0] * b2[:, 2],
                          b1[:, 0] * b2[:, 1] - b1[:, 1] * b2[:, 0]), dim=-1)
        return torch.stack((b1, b2, b3), dim=-1)

    probe = torch.from_numpy(np.random.default_rng(1).standard_normal((4, 6)).astype(np.float32))
    delta = float((export_rot6d_to_rotmat(probe) - head_module.rot6d_to_rotmat(probe)).abs().max())
    if delta > 1e-6:
        raise SystemExit("rot6d replacement differs: %.3e" % delta)
    head_module.rot6d_to_rotmat = export_rot6d_to_rotmat

    class HandPose(torch.nn.Module):
        """Backbone plus decoder head, returning only the per-joint rotations."""

        def __init__(self, model):
            super().__init__()
            self.backbone = model.backbone
            self.mano_head = model.mano_head

        def forward(self, image):
            features = self.backbone(image)
            params, _cam, _list = self.mano_head(features)
            return params["hand_pose"]

    model = HandPose(hamer).eval()
    generator = np.random.default_rng(0)
    image = generator.standard_normal((BATCH, 3, HEIGHT, WIDTH)).astype(np.float32)
    tensor = torch.from_numpy(image)
    with torch.no_grad():
        expected = model(tensor)

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    data = TARGET.with_suffix(".data")
    data.unlink(missing_ok=True)
    torch.onnx.export(
        model, (tensor,), str(TARGET),
        input_names=["image"], output_names=["hand_pose"],
        dynamic_axes={"image": {0: "batch"}, "hand_pose": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
    )
    print("graph %.1f MB data %.2f GB" % (TARGET.stat().st_size / 1e6,
                                          data.stat().st_size / 1e9 if data.exists() else 0),
          flush=True)
    PARITY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PARITY, image=image, hand_pose=expected.detach().cpu().numpy())
    print("parity reference", PARITY.name, expected.shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
