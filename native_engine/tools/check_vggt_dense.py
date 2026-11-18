"""Dense camera sampling on the fused-attention graph (the case that needed 111.7 GiB)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CLIP = ROOT / "projects" / "_native_features_test" / "gvhmr" / "input.mp4"


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")

    import cv2
    import numpy as np

    from mocap import native_vggt

    interval = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    capture = cv2.VideoCapture(str(CLIP))
    frames, index = [], 0
    while len(frames) < 160:
        ok, frame = capture.read()
        if not ok:
            break
        if index % interval == 0:
            frames.append(frame)
        index += 1
    capture.release()
    print("clip frames %d, samples %d, model %s" % (
        index, len(frames), native_vggt.resolve()[1].name), flush=True)

    began = time.perf_counter()
    result = native_vggt.extract(frames, (1080, 1920), sample_indices=list(range(len(frames))),
                                 target_len=len(frames), gpu=True)
    elapsed = time.perf_counter() - began
    camera = result["camera_RT_yup"]
    print("camera %s finite=%s elapsed %.1f s" % (
        camera.shape, bool(np.isfinite(camera).all()), elapsed), flush=True)
    rotations = camera[:, :3, :3]
    ortho = np.abs(rotations.swapaxes(-1, -2) @ rotations - np.eye(3)).max()
    print("max rotation orthogonality error %.2e" % ortho, flush=True)
    return 0 if np.isfinite(camera).all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
