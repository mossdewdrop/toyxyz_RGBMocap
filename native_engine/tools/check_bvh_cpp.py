"""Parse the BVH the probe writes and check it against the formula it used.

usage: python native_engine/tools/check_bvh_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "bvh_probe.exe"
EXPECTED = [("ROOT", "Hips", [0.0, 0.0, 0.0], 6,
             "Xposition Yposition Zposition Zrotation Xrotation Yrotation"),
            ("JOINT", "Spine", [0.0, 10.0, 0.0], 3, "Zrotation Xrotation Yrotation"),
            ("JOINT", "LeftUpLeg", [5.0, -2.0, 0.0], 3, "Zrotation Xrotation Yrotation"),
            ("JOINT", "LeftLeg", [0.0, -20.0, 0.0], 3, "Zrotation Yrotation Xrotation"),
            ("End Site", "", [0.0, -8.0, 0.0], 0, "")]
FRAMES, FRAME_TIME = 3, 1.0 / 30.0


def parse(text: str):
    joints, channels, motion = [], [], []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("ROOT ") or line.startswith("JOINT "):
            kind, name = line.split(" ", 1)
            offset = np.array([float(v) for v in
                               lines[index + 2].split()[1:4]])
            parts = lines[index + 3].split()
            count = int(parts[1])
            joints.append((kind, name, offset, count, " ".join(parts[2:])))
            channels.extend(parts[2:])
        elif line == "End Site":
            offset = np.array([float(v) for v in lines[index + 2].split()[1:4]])
            joints.append(("End Site", "", offset, 0, ""))
        elif line.startswith("Frames:"):
            count = int(line.split(":", 1)[1])
            time_line = lines[index + 1]
            frame_time = float(time_line.split(":", 1)[1])
            for row in lines[index + 2:index + 2 + count]:
                motion.append([float(v) for v in row.split()])
            return joints, channels, count, frame_time, np.asarray(motion)
        index += 1
    raise SystemExit("no MOTION section")


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="bvh_cpp_"))
    output = work / "probe.bvh"
    result = subprocess.run([str(EXE), str(output)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("bvh_probe failed: " + result.stderr)
    print("  " + result.stdout.strip())

    joints, channels, frames, frame_time, motion = parse(output.read_text(encoding="utf-8"))
    problems = []
    if len(joints) != len(EXPECTED):
        problems.append(f"{len(joints)} joints, expected {len(EXPECTED)}")
    for read, want in zip(joints, EXPECTED):
        kind, name, offset, count, order = read
        want_kind, want_name, want_offset, want_count, want_order = want
        if (kind, name, count, order) != (want_kind, want_name, want_count, want_order) or \
                not np.allclose(offset, want_offset):
            problems.append(f"joint {name or kind} reads back as "
                            f"{(kind, name, offset.tolist(), count, order)}")
    print(f"  hierarchy: {[j[1] or 'End Site' for j in joints]}")
    print(f"  channels: {len(channels)} ({channels[0]}...{channels[-1]})")
    if frames != FRAMES or abs(frame_time - FRAME_TIME) > 1e-9:
        problems.append(f"motion header says {frames} frames at {frame_time}")
    print(f"  motion: {frames} frames, frame time {frame_time:.9f}")

    worst = 0.0
    widths = [6, 3, 3, 3]  # the root carries translation, the rest rotate only
    if motion.shape[1] != sum(widths):
        problems.append(f"rows hold {motion.shape[1]} values, expected {sum(widths)}")
    for frame in range(FRAMES):
        start = 0
        for joint, width in enumerate(widths):
            row = motion[frame, start:start + width]
            start += width
            rotation = [3.0 * joint + frame, 5.0 * joint + 2.0 * frame, 7.0 * joint + 3.0 * frame]
            expected = np.array(([float(frame), 2.0 * frame, 3.0 * frame] if joint == 0 else [])
                                + rotation)
            worst = max(worst, float(np.abs(row - expected).max()))
    print(f"  values vs the probe formula: max|diff|={worst:.3e}")
    if worst > 1e-8:
        problems.append(f"values off by {worst:.3e}")

    print("OK" if not problems else "FAIL: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
