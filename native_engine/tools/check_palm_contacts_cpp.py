"""Diff the palm contact stage against `mocap/palm_contact.py`.

usage: runtime/python.exe native_engine/tools/check_palm_contacts_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.palm_contact import apply as apply_palms  # noqa: E402
from mocap.hand_lock import palm_offsets  # noqa: E402
from check_arm_solve_cpp import REST, PALM, build  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
# Same rationale as the arm solve: the reference stops its trust-region solver on
# `ftol` while the port runs a bounded Gauss-Newton to convergence.
ANGLE_LIMIT = 4.0  # degrees
FPS = 30.0


def run(name: str, frames: int, ranges, preset: str = "normal", flat: bool = True) -> bool:
    rng = np.random.default_rng(307)
    quats, roots, points, _ = build(rng, frames)
    floor = float(points[..., 1].min())
    root = roots.astype(np.float64)
    source_quat = quats.astype(np.float64)
    quat = source_quat.copy()
    reference = apply_palms(REST, root, source_quat, root, quat, PALM, FPS, "flat", floor, preset,
                            ranges, True, lambda *a, **k: None)
    solved = quat

    work = Path(tempfile.mkdtemp(prefix="palm_apply_"))
    np.savez(work / "in.npz", rest=REST, roots=roots, source_roots=roots, quats=quats,
             source_quats=quats, palm_offsets=PALM.reshape(-1), floor=np.array([floor]),
             flat=np.array([1.0 if flat else 0.0]), fps=np.array([FPS]),
             weak=np.array([1.0 if preset == "weak" else 0.0]),
             strength=np.array([0.6 if preset == "weak" else 1.0]),
             manual=np.array([1.0]), counts=np.array([len(t) for t in ranges], np.int64),
             ranges=np.asarray([pair for track in ranges for pair in track],
                               np.int64).reshape(-1, 2))
    process = subprocess.run([str(EXE), "--palm-apply", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: --palm-apply failed: {process.stderr}")
    for line in process.stdout.strip().splitlines():
        print("  " + line)
    with np.load(work / "out.npz") as archive:
        cpp_quats = archive["quats"].reshape(-1, 4)
        cpp_segments = archive["segments"].reshape(-1, 6)

    fields = dict(piece.split("=") for piece in process.stdout.split()[1:])
    delta = (Rotation.from_quat(solved.reshape(-1, 4)[:, [1, 2, 3, 0]]).inv() *
             Rotation.from_quat(cpp_quats.astype(np.float64)[:, [1, 2, 3, 0]])).magnitude()
    angle_error = float(np.rad2deg(delta.max()))
    expected = [[segment["foot"], segment["start"], segment["end"], *segment["anchor"]]
                for segment in reference["segments"]]
    segments_ok = (len(expected) == len(cpp_segments)
                   and np.abs(np.asarray(expected, np.float64).reshape(-1, 6)
                              - cpp_segments).max() <= 1e-9)
    error_key = "error" if preset != "weak" else "partial"
    counts_ok = (int(reference["contacts"]) == int(fields["contacts"])
                 and len(reference["temporal_tiles"]) == int(fields["tiles"])
                 and int(reference["limited_frames"]) == int(fields["limited"]))
    numbers = [
        abs(float(fields[error_key]) - reference["full_lock_palm_error_max_m" if preset != "weak"
                                           else "partial_lock_palm_error_max_m"]),
        abs(float(fields["speed"].split("/")[0]) - reference["palm_speed_before_p95_mps"]),
        abs(float(fields["speed"].split("/")[1]) - reference["palm_speed_after_p95_mps"]),
    ]
    numbers_ok = max(numbers) <= 1e-3
    print(f"  {name}: frames={frames} quats={angle_error:.3f} deg segments={segments_ok} "
          f"counts={counts_ok} numbers={max(numbers):.2e}")
    ok = angle_error <= ANGLE_LIMIT and segments_ok and counts_ok and numbers_ok
    print(f"  -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ok = []
    ok.append(run("both palms", 40, [[(8, 26)], [(12, 30)]]))
    ok.append(run("weak preset", 40, [[(4, 20)], [(16, 34)]], preset="weak"))
    ok.append(run("single hand", 24, [[(2, 18)], []]))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
