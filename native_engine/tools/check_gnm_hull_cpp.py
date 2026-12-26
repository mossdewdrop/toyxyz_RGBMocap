"""Check the teeth/tongue convex-hull intersection terms against official values.

Expected totals come from the official convex_hull.ConvexHullIntersectionLoss
(the five tests configured in face_losses.build_face_loss: teeth weight 1e8,
tongue weight 1e5, padding 2 mm, 192 / 400 sampled query points) evaluated with
the JAX reference on the GNM Head v4 model for the poses gnm_hull_probe builds.

usage: check.cmd check_gnm_hull_cpp.py [--weights <dir>]
"""
from __future__ import annotations

import json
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


EXE = _find_executable("gnm_hull_probe")
GROUPS = ROOT / "models" / "graphs" / "face" / "gnm" / "vertex_groups"


def weights_root():
    argument = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else ""
    for candidate in (argument, os.environ.get("GNM_WEIGHTS", ""), "U:/GNM/weights"):
        if candidate and (Path(candidate) / "shape" / "v4_0" / "gnm_head.npz").is_file():
            return Path(candidate)
    return None


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_hull_probe is not built")
        return 0
    if not (GROUPS / "convex_hull_tests.npz").is_file():
        print("  skipped: vertex_groups (convex_hull_tests.npz) are not in models/graphs/face/gnm")
        return 0
    root = weights_root()
    if root is None:
        print("  skipped: GNM weights not found (set GNM_WEIGHTS or --weights)")
        return 0
    model = root / "shape" / "v4_0" / "gnm_head.npz"
    cases = [
        ("template pose", ["--zero"], 0.0, 1e-9),
        ("seed-3 expression 2.5", ["--seed", "3", "--expr-scale", "2.5"], 1.494545698, None),
    ]
    ok = True
    for label, extra, expected, absolute in cases:
        result = subprocess.run(
            [str(EXE), "--model", str(model), "--groups", str(GROUPS), "--check-grad"] + extra,
            capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_hull_probe failed: " + (result.stderr or "").strip())
        report = json.loads(result.stdout)
        if absolute is not None:
            good = abs(report["total"] - expected) <= absolute
        else:
            good = abs(report["total"] - expected) <= expected * 1e-3
        good &= report["gradient_check"] <= 1e-3
        ok &= good
        print(f"  hull terms ({label}): {report['total']:.6e} vs official "
              f"{expected:.6e}, grad check {report['gradient_check']:.1e} -> "
              f"{'OK' if good else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
