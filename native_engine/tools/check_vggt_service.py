"""Parity check for the native VGGT camera.

Feeds real crops from the test clip through the service and compares the pose
encoding with the fp32 torch model. Also runs a second frame count so the dynamic
axes are exercised, not just assumed.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CLIP = ROOT / "projects" / "_native_features_test" / "gvhmr" / "input.mp4"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch

    from mocap import native_vggt
    # Importing the runtime first puts third_party/vggt-omega on sys.path.
    from flowhmr.utils.runtime_vggt_camera import DEFAULT_VGGT_OMEGA_CKPT
    from vggt_omega.models import VGGTOmega

    located = native_vggt.resolve()
    if located is None:
        raise RuntimeError("native camera service is not available")
    executable, model_path = located

    capture = cv2.VideoCapture(str(CLIP))
    frames = []
    while len(frames) < 8:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    print("frames read", len(frames), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference_model = VGGTOmega(enable_depth=False, autocast=False).eval()
    state = torch.load(DEFAULT_VGGT_OMEGA_CKPT, map_location="cpu")
    state = {key: value for key, value in state.items() if not key.startswith("dense_head.")}
    reference_model.load_state_dict(state)
    reference_model = reference_model.to(device)
    print("torch camera on", device, flush=True)

    worst = 0.0
    for count in (4, 8):
        images, image_size_hw = native_vggt.preprocess(frames[:count])
        print("count %d input %s image_size_hw %s" % (count, images.shape, image_size_hw),
              flush=True)
        service = native_vggt.VggtService(executable, model_path,
                                          gpu=torch.cuda.is_available())
        try:
            native = service.pose_encoding(images)
        finally:
            service.close()
        with torch.no_grad():
            reference = reference_model(torch.from_numpy(images).to(device))["pose_enc"]
        ref_np = reference.detach().float().cpu().numpy()
        delta = np.abs(native - ref_np)
        worst = max(worst, float(delta.max()))
        print("count %d pose_enc diff max %.3e mean %.3e (scale %.2f)" % (
            count, delta.max(), delta.mean(), float(np.abs(ref_np).max())), flush=True)
    print("worst %.3e" % worst, flush=True)
    return 0 if worst < 1e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
