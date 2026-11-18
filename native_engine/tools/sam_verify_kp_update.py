"""Verify the functional keypoint-token update against the model's own methods."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import cv2
    import numpy as np
    import torch
    from mocap.flow_sam import build_extractor, extract_tokens
    import sam_kp_update

    extractor = build_extractor(torch.device("cuda"), fast=True, low_memory=False)
    model = extractor.estimator.model

    records = []
    original_2d = model.keypoint_token_update_fn
    original_3d = model.keypoint3d_token_update_fn
    state = {}

    def patched_2d(start, image_embeddings, tokens, augment, pose_output, layer_idx):
        state["start"] = start
        state["image"] = image_embeddings.detach().clone()
        state["tokens"] = tokens.detach().clone()
        state["augment"] = augment.detach().clone()
        state["pose"] = {k: (v.detach().clone() if torch.is_tensor(v) else v)
                         for k, v in pose_output.items()}
        out = original_2d(start, image_embeddings, tokens, augment, pose_output, layer_idx)
        state["after2d"] = (out[0].detach().clone(), out[1].detach().clone())
        return out

    def patched_3d(start, tokens, augment, pose_output, layer_idx):
        state["start3d"] = start
        out = original_3d(start, tokens, augment, pose_output, layer_idx)
        state["after3d"] = (out[0].detach().clone(), out[1].detach().clone())
        if "start3d" in state:
            records.append(dict(state))
        return out

    model.keypoint_token_update_fn = patched_2d
    model.keypoint3d_token_update_fn = patched_3d

    tracking = np.load(PROJECT / "tracking.npz")
    boxes = torch.from_numpy(tracking["boxes"][:1].copy())
    k = torch.from_numpy(tracking["K"][None].copy())
    capture = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = capture.read()
    capture.release()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    token, _outputs = extract_tokens(extractor, image, boxes, k, placement=True)
    model.keypoint_token_update_fn = original_2d
    model.keypoint3d_token_update_fn = original_3d
    print("updates recorded:", len(records), "token", tuple(token.shape), flush=True)
    if not records:
        return 1

    first = records[0]
    module = sam_kp_update.KeypointTokenUpdate(model, int(first["start"]), int(first["start3d"]))
    module = module.to(torch.device("cuda"))
    pose = first["pose"]
    with torch.no_grad():
        new_tokens, new_augment = module(
            first["tokens"], first["augment"], first["image"],
            pose["pred_keypoints_2d_cropped"], pose["pred_keypoints_2d_depth"],
            pose["pred_keypoints_3d"])
    ref_tokens, ref_augment = first["after3d"]
    print("start2d", first["start"], "start3d", first["start3d"], flush=True)
    print("tokens parity %.3e" % float((new_tokens - ref_tokens).abs().max()), flush=True)
    print("augment parity %.3e" % float((new_augment - ref_augment).abs().max()), flush=True)

    import onnx
    import onnxruntime as ort
    target = ROOT / "native_engine" / "onnx" / "sam" / "keypoint_update.onnx"
    args = (first["tokens"], first["augment"], first["image"],
            pose["pred_keypoints_2d_cropped"], pose["pred_keypoints_2d_depth"],
            pose["pred_keypoints_3d"])
    torch.onnx.export(module.eval(), args, str(target), opset_version=17,
                      input_names=["tokens", "augment", "image_feature", "kps2d_cropped",
                                   "kps2d_depth", "kps3d"],
                      output_names=["tokens_out", "augment_out"],
                      do_constant_folding=True, dynamo=False)
    model_onnx = onnx.load(str(target), load_external_data=False)
    empty = len([n for n in model_onnx.graph.node if any(x == "" for x in n.input)])
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    produced = session.run(None, {name: value.detach().cpu().numpy()
                                 for name, value in zip(
                                     ["tokens", "augment", "image_feature", "kps2d_cropped",
                                      "kps2d_depth", "kps3d"], args)})
    print("onnx nodes %d size %.2f MB empty %d" % (
        len(model_onnx.graph.node), target.stat().st_size / 1e6, empty), flush=True)
    for label, got, expected in (("tokens", produced[0], ref_tokens),
                                 ("augment", produced[1], ref_augment)):
        delta = np.abs(got - expected.detach().cpu().numpy()).max()
        print("onnx %s parity %.3e" % (label, float(delta)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
