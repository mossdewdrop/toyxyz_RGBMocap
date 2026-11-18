"""Diff the palm support phases and window targets against `mocap/palm_contact.py`.

usage: runtime/python.exe native_engine/tools/check_palm_tracks_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.palm_contact import Tracks  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-12


def build(rng: np.random.Generator, frames: int):
    """Two hands, each pressing twice at two different heights."""
    points = rng.normal(scale=0.02, size=(frames, 2, 3))
    points[:, 0, 0] += 0.30
    points[:, 1, 0] -= 0.30
    points[:, :, 2] += 0.40
    third = max(1, frames // 3)
    points[third:2 * third, 0, 1] = -1.10
    points[third:2 * third, 1, 1] = -1.05
    points[2 * third:, 0, 1] = -0.95
    ranges = [[(0, third), (2 * third, frames)], [(third // 2, third + third // 2)]]
    return points, ranges


def run(name: str, frames: int, flat: bool, weights: dict, rng: np.random.Generator) -> bool:
    points, ranges = build(rng, frames)
    first, last = 0, frames
    work = Path(tempfile.mkdtemp(prefix="tracks_"))
    payload = {"points": points.reshape(-1), "counts": np.array([len(r) for r in ranges], np.int64),
               "ranges": np.asarray([pair for track in ranges for pair in track], np.int64).reshape(-1, 2),
               "floor": np.array([-1.2]), "flat": np.array([1.0 if flat else 0.0]),
               "window": np.array([first, last], np.int64), "hand": np.array([0], np.int64)}
    if weights:
        keys = sorted(weights)
        payload["weight_keys"] = np.asarray(keys, np.int64)
        payload["weight_values"] = np.asarray([weights[key] for key in keys], np.float64).reshape(-1)
    np.savez(work / "in.npz", **payload)
    process = subprocess.run([str(EXE), "--palm-tracks", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: --palm-tracks failed: {process.stderr}")
    print("  " + process.stdout.strip())
    with np.load(work / "out.npz") as archive:
        phases = archive["phases"].reshape(-1, 6)
        target = archive["target"]

    tracks = Tracks(points, ranges, -1.2, "flat" if flat else "multi_level")
    rows = np.asarray([[hand, p["start"], p["end"], *p["anchor"]]
                       for hand in (0, 1) for p in tracks.phases[hand]], np.float64).reshape(-1, 6)
    expected = tracks.window(0, first, last, weights if weights else None)[2]
    phase_error = float(np.abs(phases - rows).max()) if phases.size else 0.0
    target_error = float(np.abs(target - expected).max())
    ok = phase_error <= LIMIT and target_error <= LIMIT
    print(f"  {name}: phases={len(phases)}/{len(rows)} targets={len(target)} "
          f"phases={phase_error:.3e} target={target_error:.3e} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    rng = np.random.default_rng(193)
    frames = 48
    ok = []
    ok.append(run("flat", frames, True, {}, rng))
    ok.append(run("multi level", frames, False, {}, rng))
    blend = np.zeros(frames)
    blend[8:24] = np.linspace(0.0, 1.0, 16)
    second = np.zeros(frames)
    second[8:24] = 1.0 - blend[8:24]
    ok.append(run("stance blend", frames, True, {0: blend, 1: second}, rng))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
