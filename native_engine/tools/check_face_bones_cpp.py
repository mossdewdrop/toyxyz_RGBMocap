"""Check the expression-bone layer: the table, the rest pose, the drives, the ranges.

Every face sink reads this table, so the check holds it to what the design promises:
twenty bones, left and right mirrored exactly, a neutral parameter set that moves
nothing, limits that no parameter combination can exceed, rest positions inside a real
face, and drives with the right bone and the right sign — opening the jaw swings the
chin away and not towards, a closed left eye moves only the left lids, and a gaze
turns both eyes together.

usage: check.cmd check_face_bones_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_bones_probe.exe"

# The parameters, in the order `face::names()` declares them.
PARAMETERS = [
    "jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right",
    "squint_left", "squint_right", "brow_up_left", "brow_up_right",
    "brow_inner_left", "brow_inner_right", "mouth_corner_up_left",
    "mouth_corner_up_right", "mouth_wide", "lip_pucker", "lip_roll_upper",
    "lip_roll_lower", "cheek_up_left", "cheek_up_right", "gaze_x", "gaze_y",
    "head_yaw", "head_pitch", "head_roll",
]


def run(**values: float) -> dict:
    row = [values.get(name, 0.0) for name in PARAMETERS]
    arguments = [str(EXE)] + (["--values", ",".join(f"{value:.6f}" for value in row)]
                              if any(row) else [])
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("face_bones_probe failed: " + (result.stderr or "").strip())
    return json.loads(result.stdout)


def bone(report: dict, name: str) -> dict:
    return next(entry for entry in report["bones"] if entry["name"] == name)


def main() -> int:
    if not EXE.is_file():
        print("  skipped: face_bones_probe is not built")
        return 0
    ok = True
    neutral = run()
    names = neutral["names"]

    # A neutral parameter set leaves every bone where it was bound.
    still = all(np.abs(bone(neutral, name)["rotate"]).max() == 0.0
                and np.abs(bone(neutral, name)["shift"]).max() == 0.0 for name in names)
    ok &= still
    print(f"  neutral: {len(names)} bones at rest -> {'OK' if still else 'FAIL'}")

    # Left and right are the same bone mirrored, or a rigger binds one side wrong.
    mirrored = []
    for name in names:
        if not name.endswith(".L"):
            continue
        other = name[:-2] + ".R"
        left, right = bone(neutral, name)["at"], bone(neutral, other)["at"]
        mirrored.append(abs(left[0] + right[0]) < 1e-9
                        and abs(left[1] - right[1]) < 1e-9
                        and abs(left[2] - right[2]) < 1e-9)
    ok &= all(mirrored)
    print(f"  left/right mirrored: {sum(mirrored)}/{len(mirrored)} pairs -> "
          f"{'OK' if all(mirrored) else 'FAIL'}")

    # Rest positions are anthropometry: within a face's own extent, measured in
    # interocular distances from the midpoint of the eyes.
    inside = True
    for name in names:
        x, y, z = bone(neutral, name)["at"]
        inside &= abs(x) <= 0.8 and -0.4 <= y <= 1.0 and abs(z) <= 0.7
    ok &= inside
    print(f"  rest inside a face: {'OK' if inside else 'FAIL'}")

    # No parameter value exceeds a bone's declared range: each parameter alone at the
    # ends of its own range, then every parameter at once at both ends.
    violated = []
    sweeps = [{name: value} for name in PARAMETERS for value in (-1.0, 1.0, 1.5)]
    sweeps.append({name: 1.5 for name in PARAMETERS})
    sweeps.append({name: -1.0 for name in PARAMETERS})
    for values in sweeps:
        report = run(**values)
        for entry in report["bones"]:
            if np.abs(entry["rotate"]).max() > entry["limit_rotate"] + 1e-9:
                violated.append((entry["name"], "rotate", values))
            if np.abs(entry["shift"]).max() > entry["limit_shift"] + 1e-9:
                violated.append((entry["name"], "shift", values))
    ok &= not violated
    print(f"  {len(sweeps)} extremes within limits: "
          f"{'OK' if not violated else 'FAIL ' + str(violated[:2])}")

    # Drives: the jaw opens the chin away, one eye closes one lid pair, and a gaze
    # turns both eyes the same way.
    opened = run(jaw_open=1.0)
    jaw = bone(opened, "jaw")["rotate"]
    jaw_ok = jaw[0] < -20.0 and abs(jaw[1]) < 1e-9 and abs(jaw[2]) < 1e-9
    ok &= jaw_ok
    print(f"  jaw_open 1.0: jaw rotates {jaw[0]:+.1f} deg about x -> "
          f"{'OK' if jaw_ok else 'FAIL'}")

    blinked = run(blink_left=1.0)
    upper_l = bone(blinked, "lidUpper.L")["shift"]
    lower_l = bone(blinked, "lidLower.L")["shift"]
    upper_r = bone(blinked, "lidUpper.R")["shift"]
    lid_ok = upper_l[1] > 0.2 and lower_l[1] < -0.05 and np.abs(upper_r).max() == 0.0
    ok &= lid_ok
    print(f"  blink_left 1.0: left upper {upper_l[1]:+.3f}, left lower {lower_l[1]:+.3f}, "
          f"right {np.abs(upper_r).max():.3f} -> {'OK' if lid_ok else 'FAIL'}")

    looked = run(gaze_x=1.0, gaze_y=-1.0)
    left_eye = bone(looked, "eye.L")["rotate"]
    right_eye = bone(looked, "eye.R")["rotate"]
    gaze_ok = (abs(left_eye[1] - right_eye[1]) < 1e-9
               and abs(left_eye[0] - right_eye[0]) < 1e-9
               and left_eye[1] > 20.0 and left_eye[0] > 20.0)
    ok &= gaze_ok
    print(f"  gaze (1, -1): both eyes yaw {left_eye[1]:+.1f}, pitch {left_eye[0]:+.1f} -> "
          f"{'OK' if gaze_ok else 'FAIL'}")

    # A restrained gaze is reported as undriven, so a sink can leave the eyes at rest
    # instead of inventing a direction.
    withheld = run()["gaze_driven"] is False
    ok &= withheld
    print(f"  gaze withheld is flagged: {'OK' if withheld else 'FAIL'}")

    # The drives are monotonic: more of a parameter never moves a bone back.
    steps = [bone(run(jaw_open=value), "jaw")["rotate"][0]
             for value in (0.0, 0.25, 0.5, 0.75, 1.0)]
    monotonic = all(later <= earlier + 1e-9 for earlier, later in zip(steps, steps[1:]))
    ok &= monotonic
    print(f"  jaw_open 0 -> 1 is monotonic: {' '.join(f'{value:.1f}' for value in steps)} -> "
          f"{'OK' if monotonic else 'FAIL'}")

    # The table also travels as data, for a rig tool that must bind what the engine
    # drives: the file it writes has to be the same document the probe prints.
    with tempfile.TemporaryDirectory(prefix="face-bones-") as room:
        path = Path(room) / "face_bones.json"
        subprocess.run([str(EXE), "--table", str(path)], check=True, capture_output=True)
        written = json.loads(path.read_text(encoding="utf-8"))
    published = (written["count"] == neutral["count"]
                 and written["names"] == neutral["names"]
                 and written["bones"] == neutral["bones"])
    ok &= published
    print(f"  the table travels as data: {path.name} matches the probe -> "
          f"{'OK' if published else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
