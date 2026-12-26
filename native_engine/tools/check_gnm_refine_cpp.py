"""Check the C++ GNM refinement on a synthetic problem with a known answer.

Builds ground-truth parameters, projects the 729 GLR landmark vertices through
the fitter camera, perturbs the start, and asks gnm_refine_probe to refine:
the reprojection error must fall sharply, and the identity/focal variants must
run and improve too.

usage: check.cmd check_gnm_refine_cpp.py [--weights <dir>]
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


EXE = _find_executable("gnm_refine_probe")


def weights_root():
    argument = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else ""
    for candidate in (argument, os.environ.get("GNM_WEIGHTS", ""), "U:/GNM/weights"):
        if candidate and (Path(candidate) / "shape" / "v4_0" / "gnm_head.npz").is_file():
            return Path(candidate)
    return None


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_refine_probe is not built")
        return 0
    root = weights_root()
    if root is None:
        print("  skipped: GNM weights not found (set GNM_WEIGHTS or --weights)")
        return 0
    model = root / "shape" / "v4_0" / "gnm_head.npz"
    meta = ROOT / "models" / "graphs" / "face" / "gnm" / "glr_meta.json"
    if not meta.is_file():
        print("  skipped: glr_meta.json is not in models/graphs/face/gnm")
        return 0
    ok = True
    for label, extra in (("expression/pose/translation", []),
                         ("plus identity", ["--identity"]),
                         ("plus focal", ["--focal"])):
        result = subprocess.run(
            [str(EXE), "--model", str(model), "--meta", str(meta), "--steps", "250"]
            + extra, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_refine_probe failed: " + (result.stderr or "").strip())
        report = json.loads(result.stdout)
        improved = report["after"] < max(0.5, report["before"] * 0.15)
        ok &= improved
        print(f"  refine ({label}): {report['before']:.2f} px -> {report['after']:.2f} px -> "
              f"{'OK' if improved else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
