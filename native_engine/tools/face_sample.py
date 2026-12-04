"""A demo `face_params.npz`, for trying the face exports without a recorded close-up.

    python face_sample.py --out face_params.npz [--frames 150] [--fps 30]

It is a plausible take, not a measurement: blinks every 1.5 s, a slower jaw, a gaze sweep, a smile
that squints the eyes and lifts the brows, and a small head sway. The 24 channels are in the
stage's own order. Written with the standard library only (a `.npy` is a header plus raw bytes, a
`.npz` is a stored zip of them), so any Python runs it.
"""
from __future__ import annotations

import argparse
import math
import struct
import zipfile
from pathlib import Path

CHANNELS = ["jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right", "squint_left",
            "squint_right", "brow_up_left", "brow_up_right", "brow_inner_left",
            "brow_inner_right", "mouth_corner_up_left", "mouth_corner_up_right", "mouth_wide",
            "lip_pucker", "lip_roll_upper", "lip_roll_lower", "cheek_up_left", "cheek_up_right",
            "gaze_x", "gaze_y", "head_yaw", "head_pitch", "head_roll"]


def npy(header: str, body: bytes) -> bytes:
    text = header.encode("ascii")
    remainder = (10 + len(text) + 1) % 64
    text += b" " * ((64 - remainder) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text + body


def blink(frame: int, period: int, width: int) -> float:
    phase = frame % period
    if phase >= width:
        return 0.0
    # Up over the first half, down over the second: a lid that closes and opens.
    return math.sin(math.pi * phase / width)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="face_params.npz")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--fps", type=float, default=30.0)
    options = parser.parse_args()

    names = {name: position for position, name in enumerate(CHANNELS)}
    rows = []
    for frame in range(max(1, options.frames)):
        seconds = frame / options.fps
        value = [0.0] * len(CHANNELS)
        lid = blink(frame, 45, 8)
        jaw = 0.5 + 0.5 * math.sin(2.0 * math.pi * seconds / 2.5)
        smile = 0.5 + 0.5 * math.sin(2.0 * math.pi * seconds / 4.0)
        value[names["blink_left"]] = lid
        value[names["blink_right"]] = lid
        value[names["jaw_open"]] = 0.55 * jaw
        value[names["jaw_side"]] = 0.15 * math.sin(2.0 * math.pi * seconds)
        value[names["gaze_x"]] = 0.6 * math.sin(2.0 * math.pi * seconds / 3.0)
        value[names["gaze_y"]] = 0.3 * math.sin(2.0 * math.pi * seconds / 5.0)
        value[names["brow_up_left"]] = 0.25 * lid + 0.2 * smile
        value[names["brow_up_right"]] = 0.25 * lid + 0.2 * smile
        value[names["brow_inner_left"]] = 0.3 * smile
        value[names["brow_inner_right"]] = 0.3 * smile
        value[names["mouth_corner_up_left"]] = 0.8 * smile
        value[names["mouth_corner_up_right"]] = 0.8 * smile
        value[names["mouth_wide"]] = 0.3 * smile
        value[names["squint_left"]] = 0.4 * smile
        value[names["squint_right"]] = 0.4 * smile
        value[names["cheek_up_left"]] = 0.3 * smile
        value[names["cheek_up_right"]] = 0.3 * smile
        value[names["head_yaw"]] = 0.12 * math.sin(2.0 * math.pi * seconds / 6.0)
        value[names["head_pitch"]] = 0.06 * math.sin(2.0 * math.pi * seconds / 7.0)
        value[names["head_roll"]] = 0.05 * math.sin(2.0 * math.pi * seconds / 9.0)
        rows.append([max(0.0, min(1.0, item)) for item in value])

    frames = len(rows)
    values = b"".join(struct.pack("<" + "f" * len(CHANNELS), *row) for row in rows)
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("values.npy", npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }"
            % (frames, len(CHANNELS)), values))
        archive.writestr("valid.npy", npy(
            "{'descr': '|u1', 'fortran_order': False, 'shape': (%d,), }" % frames,
            b"\x01" * frames))
        archive.writestr("fps.npy", npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (), }",
            struct.pack("<f", options.fps)))
    print("%s: %d frames x %d channels at %g fps" % (out, frames, len(CHANNELS), options.fps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
