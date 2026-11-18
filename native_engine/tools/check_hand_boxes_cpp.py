"""Check that the SAM stage keeps the hand boxes HaMeR crops with.

`flowhmr_project` receives two hand boxes per frame from the SAM service and now
writes them as `flow_hand_boxes.npy`. This runs the stage on a copy of the
recorded project and compares the boxes with the reference's file: the same
service, the same crops, so the boxes should agree to a fraction of a pixel.

usage: check.cmd check_hand_boxes_cpp.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "flowhmr_project.exe"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"
GOLDEN = ROOT / "_legacy_python" / "projects" / "_native_sam_test" / "person_001"
LIMIT = 3.0     # pixels; the SAM hand head is not bit-reproducible


def main() -> int:
    if not EXE.is_file():
        print("  skipped: flowhmr_project is not built")
        return 0
    if not (PROJECT / "input.mp4").is_file() or not (GOLDEN / "flow_hand_boxes.npy").is_file():
        print("  skipped: the recorded project or its hand boxes are missing")
        return 0

    work = Path(tempfile.mkdtemp(prefix="hand_boxes_"))
    copy = work / "person_001"
    shutil.copytree(PROJECT, copy)
    # The stage reads the people layout; this take keeps its tracking at the root.
    person = copy / "people" / "person_0001"
    person.mkdir(parents=True, exist_ok=True)
    shutil.copy(copy / "tracking.npz", person / "tracking.npz")
    (copy / "flow_hand_boxes.npy").unlink(missing_ok=True)
    result = subprocess.run([str(EXE), "--project", str(copy), "--gpu"], capture_output=True,
                            text=True)
    if result.returncode != 0:
        raise SystemExit(f"flowhmr_project failed:\n{result.stderr[-800:]}")
    produced = copy / "flow_hand_boxes.npy"
    ok = []
    if not produced.is_file():
        print("  hand boxes: the stage wrote no flow_hand_boxes.npy -> FAIL")
        return 1
    boxes = np.asarray(np.load(produced, allow_pickle=False))
    reference = np.load(GOLDEN / "flow_hand_boxes.npy", allow_pickle=False)
    shape_ok = boxes.shape == reference.shape == (12, 2, 4) and boxes.dtype == np.float32
    ok.append(shape_ok)
    print(f"  hand boxes: shape={boxes.shape} dtype={boxes.dtype} -> "
          f"{'OK' if shape_ok else 'FAIL'}")
    if shape_ok:
        difference = np.abs(boxes - reference)
        worst = float(difference.max())
        mean = float(difference.mean())
        finite = bool(np.isfinite(boxes).all())
        inside = bool(((boxes[:, :, 2:] >= boxes[:, :, :2]).all()))
        agree = worst <= LIMIT and mean <= 0.5 and finite and inside
        ok.append(agree)
        print(f"  against the recorded boxes: max|diff|={worst:.3f} px mean={mean:.3f} px "
              f"finite={finite} ordered={inside} (limit {LIMIT}) -> {'OK' if agree else 'FAIL'}")
        print(f"  sample: frame 0 left={boxes[0, 0].round(2)} right={boxes[0, 1].round(2)}")
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
