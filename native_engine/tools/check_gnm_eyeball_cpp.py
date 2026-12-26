"""Check the eyeball contact/intersection terms against official reference values.

Expected totals come from the official EyeballCollisionLoss (CONTACT and
INTERSECTION, weight 1e5 each) evaluated with the JAX reference on the GNM Head
v4 model for the poses gnm_eyeball_probe builds (template and seed-3 random).

usage: check.cmd check_gnm_eyeball_cpp.py [--weights <dir>]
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


EXE = _find_executable("gnm_eyeball_probe")
GROUPS = ROOT / "models" / "graphs" / "face" / "gnm" / "vertex_groups"


def weights_root():
    argument = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else ""
    for candidate in (argument, os.environ.get("GNM_WEIGHTS", ""), "U:/GNM/weights"):
        if candidate and (Path(candidate) / "shape" / "v4_0" / "gnm_head.npz").is_file():
            return Path(candidate)
    return None


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_eyeball_probe is not built")
        return 0
    if not GROUPS.is_dir():
        print("  skipped: vertex_groups are not in models/graphs/face/gnm")
        return 0
    root = weights_root()
    if root is None:
        print("  skipped: GNM weights not found (set GNM_WEIGHTS or --weights)")
        return 0
    model = root / "shape" / "v4_0" / "gnm_head.npz"
    cases = [
        ("template pose", ["--zero"], 1.140698e-03),
        ("seed-3 random pose", ["--seed", "3"], 6.683744e-03),
    ]
    ok = True
    for label, extra, expected in cases:
        result = subprocess.run(
            [str(EXE), "--model", str(model), "--groups", str(GROUPS)] + extra,
            capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_eyeball_probe failed: " + (result.stderr or "").strip())
        report = json.loads(result.stdout)
        good = abs(report["total"] - expected) <= expected * 1e-3
        ok &= good
        print(f"  eyeball terms ({label}): {report['total']:.6e} vs official "
              f"{expected:.6e} -> {'OK' if good else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
