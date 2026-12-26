"""Check the sticky-lips anatomical term against official reference values.

The expected losses were computed with the official `StickyLipsLoss.from_gnm`
on the GNM Head v4 model (JAX reference in the server's py3.12 venv) for the
same deterministic poses gnm_sticky_probe builds: the template pose and seed-3
random parameters (expression sigma 0.3, rotations sigma 0.05, z = 0.4 m).

usage: check.cmd check_gnm_sticky_cpp.py [--weights <dir>]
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


EXE = _find_executable("gnm_sticky_probe")


def weights_root():
    argument = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else ""
    for candidate in (argument, os.environ.get("GNM_WEIGHTS", ""), "U:/GNM/weights"):
        if candidate and (Path(candidate) / "shape" / "v4_0" / "gnm_head.npz").is_file():
            return Path(candidate)
    return None


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_sticky_probe is not built")
        return 0
    root = weights_root()
    if root is None:
        print("  skipped: GNM weights not found (set GNM_WEIGHTS or --weights)")
        return 0
    model = root / "shape" / "v4_0" / "gnm_head.npz"
    cases = [
        ("template pose", ["--zero"], 1.723588e-05),
        ("seed-3 random pose", ["--seed", "3"], 2.264854e-04),
    ]
    ok = True
    for label, extra, expected in cases:
        result = subprocess.run([str(EXE), "--model", str(model)] + extra,
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_sticky_probe failed: " + (result.stderr or "").strip())
        report = json.loads(result.stdout)
        good = abs(report["loss"] - expected) <= max(1e-8, expected * 1e-4)
        ok &= good
        print(f"  sticky lips ({label}): {report['loss']:.6e} vs official "
              f"{expected:.6e} -> {'OK' if good else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
