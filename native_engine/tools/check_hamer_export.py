"""Parity check for the exported HaMeR hand-pose graph.

The export runs in the ExMR runtime (it needs torch and HaMeR's code), so it also
records one reference prediction. This check loads the consolidated graph in ONNX
Runtime and compares against that reference: same input, same per-joint rotations.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "native_engine" / "onnx" / "hamer" / "hand_pose.onnx"
REFERENCE = ROOT / "native_engine" / "data" / "hamer_parity.npz"
TOLERANCE = 1e-4


def main() -> int:
    import numpy as np
    import onnxruntime as ort

    if not MODEL.exists() or not REFERENCE.exists():
        raise SystemExit("run export/hamer_export.py first")
    with np.load(REFERENCE) as data:
        image, expected = data["image"], data["hand_pose"]
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(MODEL), options,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    actual = session.run([output_name], {input_name: image})[0]
    print("input %s output %s" % (image.shape, actual.shape), flush=True)
    delta = np.abs(actual - expected).max()
    orthogonality = np.abs(actual.swapaxes(-1, -2) @ actual - np.eye(3)).max()
    print("hand_pose max %.3e | rotation orthogonality %.3e" % (delta, orthogonality),
          flush=True)
    # Batched inputs are what the runtime uses; check a batch of one as well.
    single = session.run([output_name], {input_name: image[:1]})[0]
    print("batch of one %s max %.3e" % (single.shape, np.abs(single - expected[:1]).max()),
          flush=True)
    return 0 if delta < TOLERANCE else 1


if __name__ == "__main__":
    raise SystemExit(main())
