"""Check the C++ chunked temporal fitting on a synthetic smooth sequence.

gnm_temporal_probe builds a smooth ground-truth sequence, projects the 729
landmarks, adds independent per-frame noise, and runs gnm::refine_temporal
(the reference video preset's chunked stage with the temporal smoothness
terms). The reprojection error must fall sharply and the expression
acceleration / translation velocity must drop.

usage: check.cmd check_gnm_temporal_cpp.py [--weights <dir>]
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
def _find_executable(name: str):
    for folder in (ROOT / "native_engine" / "build_gpu" / "Release",
                   ROOT / "native_engine" / "build_gpu"):
        for candidate in (folder / (name + ".exe"), folder / name):
            if candidate.is_file():
                return candidate
    return None


EXE = _find_executable("gnm_temporal_probe")
META = ROOT / "models" / "graphs" / "face" / "gnm" / "glr_meta.json"
GROUPS = ROOT / "models" / "graphs" / "face" / "gnm" / "vertex_groups"


def weights_root():
    argument = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else ""
    for candidate in (argument, os.environ.get("GNM_WEIGHTS", ""), "U:/GNM/weights"):
        if candidate and (Path(candidate) / "shape" / "v4_0" / "gnm_head.npz").is_file():
            return Path(candidate)
    return None


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_temporal_probe is not built")
        return 0
    root = weights_root()
    if root is None:
        print("  skipped: GNM weights not found (set GNM_WEIGHTS or --weights)")
        return 0
    if not META.is_file():
        print("  skipped: glr_meta.json is not in models/graphs/face/gnm")
        return 0
    model = root / "shape" / "v4_0" / "gnm_head.npz"
    ok = True
    result = subprocess.run(
        [str(EXE), "--model", str(model), "--meta", str(META), "--frames", "8",
         "--steps", "100", "--no-anatomical"],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("gnm_temporal_probe failed: " + (result.stderr or "").strip())
    report = json.loads(result.stdout)
    good = report["after"] < max(1.0, report["before"] * 0.3)
    good &= report["accel_after"] < report["accel_before"]
    good &= report["trans_velocity_after"] < report["trans_velocity_before"]
    ok &= good
    print(f"  temporal (100 steps): reprojection {report['before']:.2f} -> "
          f"{report['after']:.2f} px, accel {report['accel_before']:.3f} -> "
          f"{report['accel_after']:.3f}, translation velocity "
          f"{report['trans_velocity_before']:.4f} -> "
          f"{report['trans_velocity_after']:.4f} -> {'OK' if good else 'FAIL'}")
    # Weighted temporal loss terms at the initial parameters against the
    # official temporal.py (pose, translation, vertex velocity, acceleration).
    expected_terms = [2.349088667e-03, 2.206067741e-01, 8.815436624e-03,
                      2.294977941e-02]
    terms = report.get("temporal_terms", [])
    terms_ok = len(terms) == 4 and all(
        abs(value - expected) <= abs(expected) * 1e-4
        for value, expected in zip(terms, expected_terms))
    ok &= terms_ok
    print("  temporal terms vs official: " + ", ".join(
        f"{value:.6e}" for value in terms) + f" -> {'OK' if terms_ok else 'FAIL'}")
    result = subprocess.run(
        [str(EXE), "--model", str(model), "--meta", str(META), "--frames", "8",
         "--steps", "150", "--calibration", "--no-anatomical"],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("gnm_temporal_probe failed: " + (result.stderr or "").strip())
    report = json.loads(result.stdout)
    good = report["after"] < max(1.5, report["before"] * 0.3)
    good &= math.isfinite(report["identity_after"])
    ok &= good
    print(f"  calibration (150 steps, 8 keyframes): reprojection "
          f"{report['before']:.2f} -> {report['after']:.2f} px, identity error "
          f"{report['identity_before']:.4f} -> {report['identity_after']:.4f} -> "
          f"{'OK' if good else 'FAIL'}")
    if (GROUPS / "convex_hull_tests.npz").is_file():
        result = subprocess.run(
            [str(EXE), "--model", str(model), "--meta", str(META), "--frames", "8",
             "--chunk", "5", "--overlap", "1", "--steps", "200",
             "--groups", str(GROUPS)],
            capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_temporal_probe failed: " + (result.stderr or "").strip())
        report = json.loads(result.stdout)
        good = report["after"] < max(2.0, report["before"] * 0.5)
        ok &= good
        print(f"  temporal (multi-chunk, anatomy): reprojection {report['before']:.2f} -> "
              f"{report['after']:.2f} px -> {'OK' if good else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
