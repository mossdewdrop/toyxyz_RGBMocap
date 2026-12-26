"""Check the GNM OpenXR post-processors against transcriptions of the reference.

The Python reference lives in gnm/shape/conversion/openxr/pca_to_openxr/
postprocessing/animation_signal_postprocessor.py (numpy only). This check
rebuilds the three filters from that source and compares against
gnm_post_probe over a synthetic sequence with tongue, jaw, wink and jitter.

usage: check.cmd check_gnm_post_cpp.py
"""
from __future__ import annotations

import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
def _find_executable(name: str):
    for folder in (ROOT / "native_engine" / "build_gpu" / "Release",
                   ROOT / "native_engine" / "build_gpu"):
        for candidate in (folder / (name + ".exe"), folder / name):
            if candidate.is_file():
                return candidate
    return None


EXE = _find_executable("gnm_post_probe")

EYES_CLOSED_L, EYES_CLOSED_R, JAW_DROP = 12, 13, 24
LID_L, LID_R, LIPS_TOWARD = 28, 29, 50
TONGUE_OUT, TONGUE_UP, TONGUE_DOWN = 63, 66, 67


def open_mouth(output, expression_index, min_jaw_drop, low, high):
    if output[JAW_DROP] < min_jaw_drop and (
            output[TONGUE_OUT] > low or output[expression_index] > low):
        t = (max(output[expression_index], output[TONGUE_OUT]) - low) / (high - low)
        t = np.clip(t, 0.0, 1.0)
        output[JAW_DROP] = max(output[JAW_DROP],
                               t * min_jaw_drop + (1.0 - t) * output[JAW_DROP])


def tongue_rules(p):
    m = p.copy()
    open_mouth(m, TONGUE_DOWN, 0.45, 0.15, 0.3)
    open_mouth(m, TONGUE_UP, 0.55, 0.1, 0.25)
    out = m.copy()
    new_out = min(m[JAW_DROP] / 0.3, m[TONGUE_OUT])
    out[TONGUE_OUT] = new_out
    out[TONGUE_DOWN] = min(m[TONGUE_DOWN], new_out * new_out)
    out[TONGUE_UP] = min(m[TONGUE_UP], new_out * new_out)
    out[LIPS_TOWARD] = min(m[LIPS_TOWARD], max(0.0, 1.0 - new_out / 0.5))
    return out


def interpolate_eye(closed, lid, close_th, start_th):
    wink = min(1.0, closed + lid * 0.5)
    if wink > close_th:
        return 1.0 - lid * 0.5
    if wink > start_th:
        f = (wink - start_th) / (close_th - start_th)
        return closed * (1.0 - f) + (1.0 - lid * 0.5) * f
    return closed


def reference(frames):
    """SelectiveSmoothing -> Tongue -> EyeWink, per frame, stateful."""
    out = []
    prev = None
    history = []
    for frame in frames:
        # SelectiveSmoothing
        cur = frame.copy()
        if prev is None:
            prev = cur.copy()
            smoothed = cur.copy()
        else:
            idx = [JAW_DROP, TONGUE_OUT]
            c = cur[idx]
            pr = prev[idx]
            term1 = np.abs(0.5 - c)
            term2 = np.abs(0.5 - pr)
            term3 = 0.75 * np.abs(0.5 - (pr + c) / 2.0)
            inner = np.maximum(term1, np.maximum(term2, term3))
            weight = (1.0 - np.clip(2.0 * inner, 0.0, 1.0)) ** 2
            factor = weight * 0.8
            smoothed = cur.copy()
            smoothed[idx] = pr * factor + c * (1.0 - factor)
            prev = smoothed.copy()
        # Tongue
        history.append(smoothed[TONGUE_OUT])
        history = history[-9:]
        tongue = smoothed.copy()
        if len(history) >= 3:
            tongue[TONGUE_OUT] = statistics.median(history)
        tongue = tongue_rules(tongue)
        # EyeWink
        wink = tongue.copy()
        wink[EYES_CLOSED_L] = interpolate_eye(wink[EYES_CLOSED_L], wink[LID_L], 0.80, 0.70)
        wink[EYES_CLOSED_R] = interpolate_eye(wink[EYES_CLOSED_R], wink[LID_R], 0.80, 0.70)
        out.append(wink)
    return np.asarray(out)


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_post_probe is not built")
        return 0
    rng = np.random.default_rng(5)
    frames = 24
    data = rng.uniform(0.0, 0.6, size=(frames, 68)).astype(np.float32)
    # Exercise every rule: tongue out with a low jaw, tongue up/down, a wink on
    # both thresholds, and a strongly jittering jaw.
    data[:, TONGUE_OUT] = 0.0
    data[3:8, TONGUE_OUT] = 0.7
    data[5:10, JAW_DROP] = 0.1
    data[12, TONGUE_UP] = 0.6
    data[13, TONGUE_DOWN] = 0.5
    data[14, LIPS_TOWARD] = 0.9
    data[:, EYES_CLOSED_L] = 0.6
    data[16:20, EYES_CLOSED_L] = 0.78
    data[:, LID_L] = 0.3
    data[:, EYES_CLOSED_R] = 0.85
    data[5:15, JAW_DROP] = rng.uniform(0.0, 1.0, size=10)
    data += rng.uniform(-0.01, 0.01, size=data.shape).astype(np.float32)
    data = np.clip(data, 0.0, 1.0).astype(np.float32)

    want = reference(data.astype(np.float64))
    with tempfile.TemporaryDirectory() as room:
        folder = Path(room)
        np.savez(folder / "in.npz", openxr=data)
        result = subprocess.run([str(EXE), "--in", str(folder / "in.npz"),
                                 "--out", str(folder / "out.npz")],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_post_probe failed: " + result.stderr.strip())
        with np.load(folder / "out.npz") as out_file:
            got = out_file["openxr"].copy()
    diff = np.abs(got - want)
    ok = diff.max() < 2e-5
    print(f"  postprocessor sequence: max|d| {diff.max():.3e} "
          f"mean|d| {diff.mean():.3e} -> {'OK' if ok else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
