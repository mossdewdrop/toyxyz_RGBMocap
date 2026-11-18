"""Torch-free hand crops: body token -> hand boxes -> two 512 crops."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
ONNX = ROOT / "native_engine" / "onnx" / "sam"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens

    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    # Registered only after build_extractor sets up the sam_3d_body package path.
    from sam_3d_body.data.transforms.bbox_utils import get_warp_matrix
    model = extractor.estimator.model

    captured = {}
    original_hand = model.forward_decoder_hand

    def hand_hook(*args, **kwargs):
        batch = kwargs.get("batch") or {}
        if "img" not in captured:
            captured["img"] = batch["img"].detach().cpu().numpy()
            captured["affine"] = batch["affine_trans"].detach().cpu().numpy()
        return original_hand(*args, **kwargs)

    model.forward_decoder_hand = hand_hook
    tracking = np.load(PROJECT / "tracking.npz")
    box = tracking["boxes"][0].copy()
    intrinsic = tracking["K"].copy()
    stream = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = stream.read()
    stream.release()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, outputs = extract_tokens(extractor, image,
                                    torch.from_numpy(box[None].copy()),
                                    torch.from_numpy(intrinsic[None].copy()), placement=True)
    model.forward_decoder_hand = original_hand
    print("reference token", token.shape, flush=True)

    coords = outputs[0]["hand_box"] if "hand_box" in outputs[0] else None
    print("hand_box from outputs:", None if coords is None else np.asarray(coords).shape, flush=True)
    if coords is None:
        return 1
    boxes = np.asarray(coords, dtype=np.float32) * 512.0
    print("boxes[0:2]", np.round(boxes[:2], 2).tolist(), flush=True)

    affine = captured["affine"].reshape(-1, 2, 3)
    print("body affine", np.round(affine[0], 4).tolist(), flush=True)
    print("reference hand crop", captured["img"].shape, flush=True)

    def to_full(b):
        center = b[:2]
        scale = np.array([max(b[2], b[3])] * 2, np.float32)
        scale = scale / affine[0, 0, 0]
        center = (center - affine[0, :2, 2]) / affine[0, 0, 0]
        return center, scale

    left_c, left_s = to_full(boxes[0])
    right_c, right_s = to_full(boxes[1])
    print("left center/scale", np.round(left_c, 2).tolist(), np.round(left_s, 2).tolist(), flush=True)
    print("right center/scale", np.round(right_c, 2).tolist(), np.round(right_s, 2).tolist(), flush=True)

    for name, center, scale, flip in (("left", left_c, left_s, True),
                                      ("right", right_c, right_s, False)):
        source = image[:, ::-1] if flip else image
        cc = center.copy()
        if flip:
            cc[0] = image.shape[1] - cc[0]
        warp = get_warp_matrix(cc.astype(np.float32), scale.astype(np.float32), 0.0,
                               output_size=(512, 512))
        crop = cv2.warpAffine(source, warp, (512, 512), flags=cv2.INTER_LINEAR)
        cv2.imwrite(str(ROOT / "native_engine" / "data" / f"hand_{name}.png"), crop[:, :, ::-1])
        print(name, "crop saved", crop.shape, flush=True)

    np.save(str(ROOT / "native_engine" / "data" / "hand_ref_crop.npy"), captured["img"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
