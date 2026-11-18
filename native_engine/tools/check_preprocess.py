"""Compare the C++ letterbox/preprocess against ultralytics' own pipeline.

Uses ultralytics LetterBox (the exact class the Python track stage runs) as the
authority for one real video frame and diffs it against the tensor the C++
service dumped via --dump-input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from ultralytics.data.augment import LetterBox  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    import cv2

    video = cv2.VideoCapture(args.video)
    frame = None
    for _ in range(args.frame + 1):
        ok, frame = video.read()
        if not ok:
            raise RuntimeError("cannot read frame")
    video.release()

    letterbox = LetterBox((args.imgsz, args.imgsz), auto=False, stride=32)
    reference = letterbox(image=frame)
    reference = reference[..., ::-1].transpose((2, 0, 1))
    reference = reference.astype(np.float32) / 255.0

    native = np.fromfile(args.dump, dtype=np.float32)
    if native.size != reference.size:
        raise SystemExit(f"size mismatch native={native.size} reference={reference.size}")
    native = native.reshape(reference.shape)

    delta = np.abs(native - reference)
    print(f"shape={native.shape} max_abs={delta.max():.6f} mean_abs={delta.mean():.8f} "
          f"nonzero={int((delta > 0).sum())}/{delta.size}")
    per_channel = [float(delta[c].max()) for c in range(delta.shape[0])]
    print(f"max_abs_per_channel={per_channel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
