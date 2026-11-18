"""Authoritative decode check: ONNX Runtime output + ultralytics decode vs C++.

Runs the exported ONNX through Python ONNX Runtime, decodes it with
ultralytics' own non_max_suppression/scale_boxes, and compares the resulting
boxes against what detector_service.exe returns for the same frame. Agreement
here proves the C++ decode/NMS matches ultralytics, so any remaining delta
against the .pt model is torch-vs-ORT kernel numerics.
"""
from __future__ import annotations

import argparse
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from ultralytics.data.augment import LetterBox  # noqa: E402
from ultralytics.utils import ops  # noqa: E402

REQUEST_MAGIC = 0x314B5254
RESPONSE_MAGIC = 0x32525350
DETECTIONS_MAGIC = 0x31445350


def run_cpp(exe: Path, model: Path, frame: np.ndarray, gpu: bool, conf: float, iou: float) -> np.ndarray:
    command = [str(exe), "--model", str(model), "--conf", str(conf), "--iou", str(iou), "--classes", "0"]
    if gpu:
        command.append("--gpu")
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    height, width = frame.shape[:2]
    process.stdin.write(struct.pack("<6I", REQUEST_MAGIC, 1, width, height, 0, 0))
    process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.flush()
    header = struct.unpack("<5I", process.stdout.read(20))
    count = header[3]
    payload = process.stdout.read(count * 24) if count else b""
    process.stdin.close()
    process.wait(timeout=30)
    process.stdout.close()
    return np.frombuffer(payload, dtype=np.float32).reshape(count, 6)[:, :4] if count else np.zeros((0, 4), np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--model", default=str(ROOT / "native_engine" / "onnx" / "yolov8x.onnx"))
    parser.add_argument("--exe", default=str(ROOT / "native_engine" / "build" / "detector_service.exe"))
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()

    import cv2
    import onnxruntime as ort

    video = cv2.VideoCapture(args.video)
    frame = None
    for _ in range(args.frame + 1):
        ok, frame = video.read()
        if not ok:
            raise RuntimeError("cannot read frame")
    video.release()

    padded = LetterBox((640, 640), auto=False, stride=32)(image=frame)
    tensor = (padded[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
    del padded

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    raw = session.run(None, {session.get_inputs()[0].name: tensor})[0]

    prediction = ops.non_max_suppression(torch.from_numpy(raw), conf_thres=args.conf,
                                         iou_thres=args.iou, classes=[0], max_det=300)[0]
    boxes = ops.scale_boxes((640, 640), prediction[:, :4].clone(), frame.shape[:2]).numpy()
    scores = prediction[:, 4].numpy()

    cpp = run_cpp(Path(args.exe), Path(args.model), frame, args.gpu, args.conf, args.iou)

    print(f"frame={args.frame} python_ort={len(boxes)} cpp={len(cpp)}")
    for i, (box, score) in enumerate(zip(boxes, scores)):
        if i < len(cpp):
            delta = np.abs(box - cpp[i])
            print(f"  det{i} conf={score:.6f} max_abs_delta={delta.max():.6f} "
                  f"ref={np.round(box, 3)} cpp={np.round(cpp[i], 3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
