"""Diff correction settings and foot-lock range normalisation.

usage: runtime/python.exe native_engine/tools/check_contact_tools_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.correction_settings import correction_options  # noqa: E402
from mocap.foot_contacts import normalize_ranges  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"


def probe(payload: dict) -> str:
    work = Path(tempfile.mkdtemp(prefix="tools_"))
    np.savez(work / "in.npz", **payload)
    process = subprocess.run([str(EXE), "--contact-tools", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"contact tools failed: {process.stderr}")
    probe.work = work
    return process.stdout.strip()


def check_settings(name: str, options: dict) -> bool:
    output = probe({"mode": np.array([options.get("mode", "flat")]),
                    "preset": np.array([options.get("preset", "normal")]),
                    "auto_floor": np.array([1.0 if options.get("auto_floor", True) else 0.0]),
                    "floor": np.array([float(options.get("floor", 0.0))]),
                    "pelvis_offset": np.array([float(options.get("pelvis_offset", 0.0))]),
                    "foot_lock": np.array([1.0 if options.get("foot_lock", True) else 0.0]),
                    "hand_lock": np.array([1.0 if options.get("hand_lock", False) else 0.0])}).splitlines()[0]
    try:
        expected = correction_options(options)
        reference = (f"settings preset={expected['preset']} mode={expected['mode']} "
                     f"auto_floor={1 if expected['auto_floor'] else 0} "
                     f"floor={expected['floor']:.6f} pelvis={expected['pelvis_offset']:.6f} "
                     f"foot={1 if expected['foot_lock'] else 0} "
                     f"hand={1 if expected['hand_lock'] else 0}")
    except ValueError as failure:
        reference = f"settings rejected: {failure}"
    ok = output == reference
    print(f"  {name}: {'OK' if ok else 'FAIL'}")
    if not ok:
        print(f"    cpp: {output}")
        print(f"    ref: {reference}")
    return ok


def check_ranges(name: str, ranges: list, frames: int) -> bool:
    pairs = [pair for track in ranges for pair in track]
    payload = {"frames": np.array([frames], np.int64),
               "counts": np.array([len(track) for track in ranges], np.int64),
               "ranges": np.asarray(pairs, np.int64).reshape(-1, 2)}
    output = probe(payload).splitlines()[-1]
    try:
        expected = normalize_ranges(ranges, frames)
        total = sum(len(track) for track in expected)
        reference = f"ranges tracks={len(expected)} pairs={total}"
    except ValueError as failure:
        reference = f"ranges rejected: {failure}"
    ok = output == reference
    print(f"  {name}: {'OK' if ok else 'FAIL'}")
    if not ok:
        print(f"    cpp: {output}")
        print(f"    ref: {reference}")
    return ok


def main() -> int:
    ok = []
    ok.append(check_settings("defaults", {}))
    ok.append(check_settings("strong flat", {"preset": "strong"}))
    ok.append(check_settings("multi level", {"mode": "multi_level", "preset": "weak"}))
    ok.append(check_settings("fixed floor", {"auto_floor": False, "floor": -0.42,
                                             "pelvis_offset": 0.12, "hand_lock": True}))
    ok.append(check_settings("bad mode", {"mode": "slope"}))
    ok.append(check_settings("bad preset", {"preset": "extreme"}))
    ok.append(check_settings("pelvis out of range", {"pelvis_offset": 0.5}))
    ok.append(check_ranges("two tracks", [[(0, 10), (10, 20)], [(5, 25)]], 40))
    ok.append(check_ranges("four tracks", [[(0, 4)], [(8, 12)], [(0, 30)], []], 40))
    ok.append(check_ranges("overlaps merge", [[(12, 20), (0, 10), (18, 26)], [(2, 3)]], 30))
    ok.append(check_ranges("out of range", [[(0, 50)], []], 40))
    ok.append(check_ranges("wrong track count", [[(0, 2)]], 40))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
