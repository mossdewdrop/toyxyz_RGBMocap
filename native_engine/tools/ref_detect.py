"""Record raw ultralytics detections for a video so the C++ service can be compared.

Mirrors mocap/engines.py:track() exactly (same checkpoint, conf, class filter)
but keeps every detection instead of only the selected actor.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

_load = torch.load


def _trusted_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _load(*args, **kwargs)


torch.load = _trusted_load

from ultralytics import YOLO  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default=str(ROOT / "models" / "yolo" / "yolov8x.pt"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    import cv2

    model = YOLO(args.weights)
    video = cv2.VideoCapture(args.video)
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total = min(total, args.max_frames)

    boxes: list[np.ndarray] = []
    confs: list[np.ndarray] = []
    counts: list[int] = []
    for index in range(total):
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {index}")
        result = model.predict(frame, device=args.device, conf=args.conf, classes=0, verbose=False)[0]
        det = result.boxes
        xyxy = det.xyxy.detach().cpu().numpy().astype(np.float32)
        score = det.conf.detach().cpu().numpy().astype(np.float32)
        boxes.append(xyxy)
        confs.append(score)
        counts.append(len(xyxy))
        if index % 20 == 0:
            print(f"frame {index}/{total} detections={len(xyxy)}", flush=True)
    video.release()

    width = max(counts) if counts else 0
    padded = np.full((len(boxes), width, 4), np.nan, dtype=np.float32)
    padded_conf = np.full((len(boxes), width), np.nan, dtype=np.float32)
    for i, (box, score) in enumerate(zip(boxes, confs)):
        padded[i, : len(box)] = box
        padded_conf[i, : len(score)] = score
    np.savez_compressed(args.out, boxes=padded, conf=padded_conf, counts=np.asarray(counts, dtype=np.int32))
    print(f"wrote {args.out} frames={len(boxes)} max_det={width} mean_det={np.mean(counts):.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
