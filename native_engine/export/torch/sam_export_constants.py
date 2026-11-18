"""Dump the SAM driver's non-graph constants into one flat binary.

The C++ driver needs the initial pose/camera embeddings, the two positional
embeddings the decoders add to the image tokens, and the four hand token blocks.
Layout, repeated per tensor:
    u32 name_len, name bytes, u32 ndim, i64 dims[ndim], f32 data[row-major]
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "native_engine" / "data" / "sam" / "constants.bin"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import torch

    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
    from mocap.flow_sam import build_extractor

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model

    def array(value) -> np.ndarray:
        return value.detach().to(torch.float32).cpu().numpy()

    with torch.no_grad():
        prompt, _mask = model.prompt_encoder(keypoints=torch.tensor([[[0.0, 0.0, -2.0]]]))
        hand_prompt = model.prompt_to_token(prompt)
        tensors = {
            "init_pose": array(model.init_pose.weight),
            "init_camera": array(model.init_camera.weight),
            "init_pose_hand": array(model.init_pose_hand.weight),
            "init_camera_hand": array(model.init_camera_hand.weight),
            "body_image_augment": array(model.prompt_encoder.get_dense_pe((32, 32))),
            "hand_image_augment": array(model.hand_pe_layer((32, 32)).unsqueeze(0)),
            "hand_box": array(model.hand_box_embedding.weight),
            "hand_keypoint": array(model.keypoint_embedding_hand.weight),
            "hand_keypoint3d": array(model.keypoint3d_embedding_hand.weight),
            "hand_prompt": array(hand_prompt),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as handle:
        for name, value in tensors.items():
            raw = name.encode("utf-8")
            handle.write(struct.pack("<I", len(raw)))
            handle.write(raw)
            handle.write(struct.pack("<I", value.ndim))
            handle.write(value.shape and struct.pack("<%dq" % value.ndim, *value.shape) or b"")
            handle.write(np.ascontiguousarray(value, dtype=np.float32).tobytes())
            print("%-22s %s" % (name, value.shape), flush=True)
    print("wrote %s (%d bytes)" % (OUT, OUT.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
