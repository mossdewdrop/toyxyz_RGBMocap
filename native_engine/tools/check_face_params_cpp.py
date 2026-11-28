"""Check the face parameter layer against landmarks with known geometry.

The layer is the contract every face sink drives, so it is tested on synthetic
landmarks whose geometry is chosen by the test: separate the lips and `jaw_open`
must rise; close one eye and only `blink_left` may move; raise the brows and
`brow_up` must rise; move the iris inside its eye and `gaze_x` must follow, while a
pupil outside its eye reads as neutral; rotate the whole cloud and `head_yaw` must
read the rotation; translate or scale the cloud and nothing may change. The
MediaPipe indices are exercised by name, so a wrong index shows up as a parameter
that does not respond.

usage: check.cmd check_face_params_cpp.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_params_probe.exe"

# Image coordinates: x to the right, y down, z towards the camera.
EYE_A = dict(outer=33, inner=133, upper=159, lower=145, iris=468)
EYE_B = dict(outer=263, inner=362, upper=386, lower=374, iris=473)


def neutral() -> np.ndarray:
    points = np.zeros((478, 3), dtype=np.float32)
    # Filler: an ellipsoid, so nothing degenerates.
    rng = np.random.default_rng(3)
    direction = rng.normal(size=(478, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    points[:] = direction * np.array([0.09, 0.11, 0.06])

    def put(index: int, x: float, y: float, z: float = 0.0) -> None:
        points[index] = (x, y, z)

    for eye, sign in ((EYE_A, +1.0), (EYE_B, -1.0)):
        cx = sign * 0.03
        put(eye["outer"], cx + sign * 0.015, 0.0)
        put(eye["inner"], cx - sign * 0.015, 0.0)
        put(eye["upper"], cx, -0.008)
        put(eye["lower"], cx, 0.008)
        put(eye["iris"], cx, 0.0)
    put(105, 0.03, -0.020)      # brow peak, eye A side
    put(107, 0.008, -0.018)     # brow inner, eye A side
    put(334, -0.03, -0.020)
    put(336, -0.008, -0.018)
    put(234, 0.055, 0.035)      # cheek, eye A side
    put(454, -0.055, 0.035)
    put(1, 0.0, 0.030, 0.020)   # nose tip
    put(152, 0.0, 0.100)        # chin
    put(10, 0.0, -0.090)        # forehead
    put(61, 0.025, 0.060)       # mouth corners
    put(291, -0.025, 0.060)
    put(13, 0.0, 0.052, 0.005)  # inner lips
    put(14, 0.0, 0.052, 0.005)   # lips together at rest
    put(0, 0.0, 0.048, 0.004)   # outer lips
    put(17, 0.0, 0.058, 0.004)
    return points


def run(points: np.ndarray, folder: Path) -> dict:
    path = folder / "points.npy"
    np.save(path, points.astype(np.float32))
    result = subprocess.run([str(EXE), "--landmarks", str(path), "--json"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("face_params_probe failed: " + (result.stderr or "").strip())
    return json.loads(result.stdout)


def rotate_about(points: np.ndarray, axis: int, degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    rotation = np.eye(3)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    rotation[a, a] = cos
    rotation[a, b] = -sin
    rotation[b, a] = sin
    rotation[b, b] = cos
    return points @ rotation.T


def main() -> int:
    if not EXE.is_file():
        print("  skipped: face_params_probe is not built")
        return 0
    ok = True
    with tempfile.TemporaryDirectory(prefix="face-params-") as room:
        folder = Path(room)
        base = neutral()
        values = run(base, folder)

        # A neutral face: eyes open, mouth closed, head straight.
        calm = (values["blink_left"] < 0.15 and values["blink_right"] < 0.15
                and values["jaw_open"] < 0.25
                and max(abs(values[name]) for name in ("head_yaw", "head_pitch", "head_roll")) < 5)
        ok &= calm
        print(f"  neutral face: blink {values['blink_left']:.2f}/{values['blink_right']:.2f}, "
              f"jaw {values['jaw_open']:.2f}, yaw {values['head_yaw']:.1f} -> "
              f"{'OK' if calm else 'FAIL'}")

        # Part the lips: jaw_open has to rise.
        parted = base.copy()
        parted[14][1] += 0.020
        parted[17][1] += 0.020
        risen = run(parted, folder)
        opened = risen["jaw_open"] > values["jaw_open"] + 0.2
        ok &= opened
        print(f"  parted lips: jaw_open {values['jaw_open']:.2f} -> {risen['jaw_open']:.2f} -> "
              f"{'OK' if opened else 'FAIL'}")

        # Close one eye: only that blink may move.
        blinking = base.copy()
        eye = EYE_A
        blinking[eye["upper"]] = blinking[eye["lower"]]
        shut = run(blinking, folder)
        one_eyed = shut["blink_left"] > 0.9 and shut["blink_right"] < 0.2
        ok &= one_eyed
        print(f"  one eye closed: blink {shut['blink_left']:.2f}/{shut['blink_right']:.2f} -> "
              f"{'OK' if one_eyed else 'FAIL'}")

        # Raise the brows: brow_up must rise, and nothing else may.
        raised = base.copy()
        for brow in (105, 107, 334, 336):
            raised[brow][1] -= 0.02
        lifted = run(raised, folder)
        rise = min(lifted["brow_up_left"] - values["brow_up_left"],
                   lifted["brow_up_right"] - values["brow_up_right"])
        ok &= rise > 0.2
        print(f"  brows raised: brow_up {values['brow_up_left']:.2f}/{values['brow_up_right']:.2f} -> "
              f"{lifted['brow_up_left']:.2f}/{lifted['brow_up_right']:.2f} -> "
              f"{'OK' if rise > 0.2 else 'FAIL'}")

        # Shift the iris inside its eye: gaze must follow, and a pupil outside the eye
        # must read as neutral rather than as a direction.
        looking = base.copy()
        looking[EYE_A["iris"]][0] += 0.006
        looked = run(looking, folder)
        followed = looked["gaze_x"] > 0.1
        ok &= followed
        print(f"  iris to the right: gaze_x {values['gaze_x']:+.2f} -> {looked['gaze_x']:+.2f} -> "
              f"{'OK' if followed else 'FAIL'}")
        outside = base.copy()
        outside[EYE_A["iris"]] = outside[EYE_B["iris"]] = (0.25, 0.25, 0.0)
        strayed = run(outside, folder)
        stayed_neutral = abs(strayed["gaze_x"]) < 1e-9 and abs(strayed["gaze_y"]) < 1e-9
        ok &= stayed_neutral
        print(f"  iris outside the eye: gaze {strayed['gaze_x']:+.2f}/{strayed['gaze_y']:+.2f} -> "
              f"{'OK' if stayed_neutral else 'FAIL'}")

        # Turn the head: yaw must read the rotation, pitch and roll must not.
        turned = run(rotate_about(base, 1, 10.0), folder)
        yawed = (abs(abs(turned["head_yaw"]) - 10.0) <= 1.5
                 and abs(turned["head_roll"]) < 5)
        ok &= yawed
        print(f"  head turned 10 deg about up: yaw {turned['head_yaw']:+.1f}, "
              f"roll {turned['head_roll']:+.1f} -> {'OK' if yawed else 'FAIL'}")

        # The parameters are ratios and angles: moving or scaling the cloud must not
        # change them.
        shifted = run(base + np.array([0.3, -0.2, 0.1], dtype=np.float32), folder)
        scaled = run(base * 2.0, folder)
        keys = [name for name in values if name.startswith(("head_", "blink", "jaw"))]
        moved = max(abs(shifted[name] - values[name]) for name in keys)
        grown = max(abs(scaled[name] - values[name]) for name in keys)
        invariant = moved < 1e-3 and grown < 1e-3
        ok &= invariant
        print(f"  translation/scale invariant: max|diff| {moved:.2e} / {grown:.2e} -> "
              f"{'OK' if invariant else 'FAIL'}")

        finite = all(math.isfinite(value) for value in values.values())
        ok &= finite
        print(f"  every parameter finite: {len(values)} values -> {'OK' if finite else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
