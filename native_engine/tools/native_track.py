"""Drive the resident C++ detector over a video and compare with the Python path.

Runs detector_service.exe as a long-lived child, streams BGR frames over its
binary stdin/stdout protocol, applies the same actor-selection rule as
mocap/engines.py:track(), and writes a tracking.npz that is directly usable by
the downstream stages.

Examples:
    # raw detections from the C++ service
    python native_engine/tools/native_track.py --video clip.mp4 --out det.npz
    # full tracking.npz + comparison against a torch reference
    python native_engine/tools/native_track.py --video clip.mp4 \
        --tracking out/tracking.npz --compare out/ref.npz --compare-tracking existing/tracking.npz
"""
from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REQUEST_MAGIC = 0x314B5254
RESPONSE_MAGIC = 0x32525350
DETECTIONS_MAGIC = 0x31445350
HEADER = struct.Struct("<6I")
RESPONSE = struct.Struct("<5I")


class DetectorService:
    def __init__(self, executable: Path, model: Path, *, gpu: bool, conf: float, iou: float,
                 imgsz: int, classes: str, max_det: int, dump_input: str | None = None):
        command = [str(executable), "--model", str(model), "--conf", str(conf), "--iou", str(iou),
                   "--imgsz", str(imgsz), "--max-det", str(max_det), "--classes", classes]
        if gpu:
            command.append("--gpu")
        if dump_input:
            command.extend(["--dump-input", dump_input])
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        bufsize=0)
        time.sleep(0.5)
        if self.process.poll() is not None:
            raise RuntimeError("detector_service exited during startup")

    def detect(self, index: int, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        height, width = frame.shape[:2]
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected BGR uint8 HxWx3 frame")
        self.process.stdin.write(HEADER.pack(REQUEST_MAGIC, 1, width, height, index, 0))
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.process.stdin.flush()

        raw = self._read(RESPONSE.size)
        magic, got_index, elapsed_us, count, tail = RESPONSE.unpack(raw)
        if magic != RESPONSE_MAGIC or tail != DETECTIONS_MAGIC:
            raise RuntimeError(f"bad response for frame {index}")
        if got_index != index:
            raise RuntimeError(f"response index {got_index} != {index}")
        if count:
            payload = self._read(count * 6 * 4)
            values = np.frombuffer(payload, dtype=np.float32).reshape(count, 6)
        else:
            values = np.zeros((0, 6), dtype=np.float32)
        return values[:, :4].copy(), values[:, 4].copy(), elapsed_us

    def _read(self, size: int) -> bytes:
        chunks = []
        remaining = size
        while remaining:
            chunk = self.process.stdout.read(remaining)
            if not chunk:
                raise RuntimeError("detector_service closed the pipe")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        try:
            self.process.stdin.write(HEADER.pack(REQUEST_MAGIC, 0, 0, 0, 0, 0))
            self.process.stdin.flush()
        except OSError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
        finally:
            for stream in (self.process.stdin, self.process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass


def select_actor(candidates: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """Same rule as mocap/engines.py: large box first, then IoU + 0.1 * relative area."""
    areas = (candidates[:, 2] - candidates[:, 0]) * (candidates[:, 3] - candidates[:, 1])
    if previous is None:
        return candidates[int(areas.argmax())]
    top_left = np.maximum(candidates[:, :2], previous[:2])
    bottom_right = np.minimum(candidates[:, 2:], previous[2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(1)
    old_area = np.prod(previous[2:] - previous[:2])
    iou = intersection / np.maximum(areas + old_area - intersection, 1)
    return candidates[int((iou + 0.1 * areas / areas.max()).argmax())]


def compare_detections(native: list[np.ndarray], reference: dict) -> None:
    counts = reference["counts"]
    ref_boxes = reference["boxes"]
    ref_conf = reference["conf"]
    frames = min(len(native), len(counts))
    count_mismatch = 0
    worst_center = 0.0
    worst_iou = 1.0
    for index in range(frames):
        got = native[index]
        want = ref_boxes[index][: counts[index]]
        if len(got) != len(want):
            count_mismatch += 1
            continue
        if not len(want):
            continue
        for box in want:
            ious = _iou_matrix(got, box)
            best = int(ious.argmax())
            worst_iou = min(worst_iou, float(ious[best]))
            center_got = (got[best][:2] + got[best][2:]) / 2
            center_want = (box[:2] + box[2:]) / 2
            worst_center = max(worst_center, float(np.abs(center_got - center_want).max()))
    print(f"detections: frames={frames} count_mismatch={count_mismatch} "
          f"worst_box_iou={worst_iou:.6f} worst_center_delta_px={worst_center:.4f}")
    del ref_conf


def _iou_matrix(boxes: np.ndarray, box: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0, dtype=np.float32)
    x1 = np.maximum(boxes[:, 0], box[0])
    y1 = np.maximum(boxes[:, 1], box[1])
    x2 = np.minimum(boxes[:, 2], box[2])
    y2 = np.minimum(boxes[:, 3], box[3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    area_a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def compare_tracking(boxes: np.ndarray, reference: dict) -> None:
    want = np.asarray(reference["boxes"], dtype=np.float32)
    frames = min(len(boxes), len(want))
    delta = np.abs(boxes[:frames] - want[:frames])
    ious = np.array([_iou_matrix(boxes[i][None, :], want[i])[0] if np.isfinite(want[i]).all()
                     else np.nan for i in range(frames)], dtype=np.float32)
    print(f"tracking: frames={frames} max_abs_delta_px={np.nanmax(delta):.4f} "
          f"mean_abs_delta_px={np.nanmean(delta):.4f} min_iou={np.nanmin(ious):.6f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default=str(ROOT / "native_engine" / "onnx" / "yolov8x.onnx"))
    parser.add_argument("--exe", default=str(ROOT / "native_engine" / "build" / "detector_service.exe"))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--classes", default="0")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--out", help="write raw per-frame detections here")
    parser.add_argument("--tracking", help="write a tracking.npz here")
    parser.add_argument("--compare", help="reference detections npz from ref_detect.py")
    parser.add_argument("--compare-tracking", help="reference tracking.npz to compare against")
    parser.add_argument("--dump-input", help="dump the preprocessed tensor of the first frame here")
    args = parser.parse_args()

    import cv2

    video = cv2.VideoCapture(args.video)
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(video.get(3)), int(video.get(4))
    if args.max_frames:
        total = min(total, args.max_frames)

    service = DetectorService(Path(args.exe), Path(args.model), gpu=args.gpu, conf=args.conf,
                              iou=args.iou, imgsz=args.imgsz, classes=args.classes,
                              max_det=args.max_det, dump_input=args.dump_input)
    detections: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    elapsed: list[float] = []
    selected: list[np.ndarray] = []
    observed: list[bool] = []
    previous = None
    began = time.perf_counter()
    try:
        for index in range(total):
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {index}")
            boxes, scores, micros = service.detect(index, frame)
            detections.append(boxes)
            confidences.append(scores)
            elapsed.append(micros)
            if len(boxes):
                previous = select_actor(boxes, previous)
                selected.append(previous.copy())
                observed.append(True)
            else:
                selected.append(np.full(4, np.nan, dtype=np.float32))
                observed.append(False)
    finally:
        service.close()
        video.release()
    wall = time.perf_counter() - began

    print(f"frames={total} wall={wall:.2f}s mean_infer={np.mean(elapsed) / 1000:.2f}ms "
          f"p50={np.percentile(elapsed, 50) / 1000:.2f}ms p95={np.percentile(elapsed, 95) / 1000:.2f}ms")

    if args.out:
        counts = np.asarray([len(b) for b in detections], dtype=np.int32)
        widest = int(counts.max()) if len(counts) else 0
        boxes_array = np.full((len(detections), widest, 4), np.nan, dtype=np.float32)
        conf_array = np.full((len(detections), widest), np.nan, dtype=np.float32)
        for i, (boxes, scores) in enumerate(zip(detections, confidences)):
            boxes_array[i, : len(boxes)] = boxes
            conf_array[i, : len(scores)] = scores
        np.savez_compressed(args.out, boxes=boxes_array, conf=conf_array, counts=counts)
        print(f"wrote {args.out}")

    if args.tracking:
        box_array = np.asarray(selected, dtype=np.float32)
        visible = np.flatnonzero(np.asarray(observed))
        if not len(visible):
            raise RuntimeError("No actor was found in the video.")
        for component in range(4):
            box_array[:, component] = np.interp(np.arange(total), visible, box_array[visible, component])
        focal = float(np.hypot(width, height))
        K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)
        Path(args.tracking).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.tracking, boxes=box_array, observed=np.asarray(observed), K=K)
        print(f"wrote {args.tracking}")
    else:
        box_array = None

    if args.compare:
        reference = np.load(args.compare)
        compare_detections(detections, reference)
    if args.compare_tracking and box_array is not None:
        compare_tracking(box_array, np.load(args.compare_tracking))
    return 0


if __name__ == "__main__":
    sys.exit(main())
