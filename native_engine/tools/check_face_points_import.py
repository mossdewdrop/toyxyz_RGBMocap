"""The Blender half of the driver-point sink.

`face_points_import.py` is shipped as data and has to run on the Blender the user has
(4.5, which the application ships) *and* on a newer one, so this drives it headless and
reads back what it made:

  * one Empty per named point, named exactly as the document names them;
  * a location key on every frame of the take, and no more;
  * LINEAR interpolation — the points are sampled at the clip's rate, so a Bezier segment
    between two samples would invent a pose nobody recorded;
  * frame 0 sitting on `rest * scale`, which is the one number that makes a take fit a rig
    of any size;
  * running it twice leaves twenty empties, not forty: the script replaces what it made.

usage: check.cmd check_face_points_import.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "native_engine" / "tools"
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_points_probe.exe"
IMPORT = TOOLS / "face_points_import.py"
SCALE = 0.063   # a plausible interocular distance in metres

def main() -> int:
    if not PROBE.is_file() or not IMPORT.is_file():
        print("  skipped: face_points_probe or face_points_import.py is absent")
        return 0
    sys.path.insert(0, str(TOOLS))
    from blender_path import locate

    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0

    ok = True
    with tempfile.TemporaryDirectory(prefix="face-points-import-") as folder:
        room = Path(folder)
        names = ("jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right",
                 "squint_left", "squint_right", "brow_up_left", "brow_up_right",
                 "brow_inner_left", "brow_inner_right", "mouth_corner_up_left",
                 "mouth_corner_up_right", "mouth_wide", "lip_pucker", "lip_roll_upper",
                 "lip_roll_lower", "cheek_up_left", "cheek_up_right", "gaze_x", "gaze_y",
                 "head_yaw", "head_pitch", "head_roll")
        frames = 3
        values = np.zeros((frames, len(names)), dtype=np.float32)
        values[1, names.index("blink_left")] = 1.0
        artifact = room / "face_params.npz"
        np.savez(artifact, values=values, valid=np.ones(frames, dtype=np.uint8),
                 fps=np.array([30.0]))
        document = room / "face_points.json"
        result = subprocess.run([str(PROBE), "--in", str(artifact), "--out", str(document)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print("  face_points_probe failed: " + (result.stderr or "").strip()[-300:])
            return 1
        written = json.loads(document.read_text(encoding="utf-8"))
        rest = {entry["name"]: np.array(entry["rest"], float) for entry in written["points"]}

        verify_out = room / "report.json"
        # Two passes in one session: the second must replace, not duplicate.
        command = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
                   "--python-exit-code", "1",
                   "--python", str(IMPORT), "--python", str(IMPORT), "--",
                   "--input", str(document), "--scale", str(SCALE),
                   "--report", str(verify_out)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 or not verify_out.is_file():
            print("  blender failed: " + ((result.stderr or "") + (result.stdout or "")
                                          ).strip()[-400:])
            return 1
        made = json.loads(verify_out.read_text(encoding="utf-8"))

        names_made = [entry["name"] for entry in made["empties"]]
        counted = len(names_made) == 20 and len(set(names_made)) == 20
        named = set(names_made) == set(rest)
        ok &= counted and named
        print(f"  twenty empties, named as the document names them: {len(names_made)} -> "
              f"{'OK' if counted and named else 'FAIL'}")

        keyed = all(entry["keys"] == frames for entry in made["empties"])
        ok &= keyed
        print(f"  every point keyed once per frame ({frames}) -> "
              f"{'OK' if keyed else 'FAIL'}")

        ok &= all(entry["linear"] for entry in made["empties"])
        linear = all(entry["linear"] for entry in made["empties"])
        print(f"  LINEAR interpolation, never a curve between samples -> "
              f"{'OK' if linear else 'FAIL'}")

        worst = max(float(np.abs(np.array(entry["first"]) -
                                rest[entry["name"]] * SCALE).max())
                    for entry in made["empties"])
        seated = worst < 1e-6
        ok &= seated
        print(f"  frame 0 sits on rest x scale (worst {worst:.2e} m) -> "
              f"{'OK' if seated else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
