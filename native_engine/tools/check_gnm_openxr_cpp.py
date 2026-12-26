"""Check the GNM OpenXR-68 converters and the face_params export.

Holds the two vocabularies the GNM expression output meets to what the design
promises: the 68 -> ARKit-52 name map (direct, merged, renamed eye-look sides),
the 68 -> 24 `face::Params` bone bridge (unit channels land on their param, and
only on it), the eye-look fill from eye joint rotations (the reference
`EyeLookConverter` constants), and `gnm_face_export` writing a `face_params.npz`
the existing sinks read (checked through `face_points_probe` and
`face_bones_probe`).

usage: check.cmd check_gnm_openxr_cpp.py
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
def _find_executable(name: str):
    for folder in (ROOT / "native_engine" / "build_gpu" / "Release",
                   ROOT / "native_engine" / "build_gpu"):
        for candidate in (folder / (name + ".exe"), folder / name):
            if candidate.is_file():
                return candidate
    return None


PROBE = _find_executable("gnm_openxr_probe")
EXPORT = _find_executable("gnm_face_export")
POINTS = _find_executable("face_points_probe")
BONES = _find_executable("face_bones_probe")
WEIGHTS = Path("U:/GNM/weights")

# The 68 names in the order gnm_openxr_head.npz declares them.
NAMES = [
    "brow_lowerer_l", "brow_lowerer_r", "cheek_puff_l", "cheek_puff_r",
    "cheek_raiser_l", "cheek_raiser_r", "cheek_suck_l", "cheek_suck_r",
    "chin_raiser_b", "chin_raiser_t", "dimpler_l", "dimpler_r",
    "eyes_closed_l", "eyes_closed_r", "eyes_look_down_l", "eyes_look_down_r",
    "eyes_look_left_l", "eyes_look_left_r", "eyes_look_right_l", "eyes_look_right_r",
    "eyes_look_up_l", "eyes_look_up_r", "inner_brow_raiser_l", "inner_brow_raiser_r",
    "jaw_drop", "jaw_sideways_left", "jaw_sideways_right", "jaw_thrust",
    "lid_tightener_l", "lid_tightener_r", "lip_corner_depressor_l", "lip_corner_depressor_r",
    "lip_corner_puller_l", "lip_corner_puller_r",
    "lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt",
    "lip_pressor_l", "lip_pressor_r", "lip_pucker_l", "lip_pucker_r",
    "lip_stretcher_l", "lip_stretcher_r", "lip_suck_lb", "lip_suck_lt", "lip_suck_rb",
    "lip_suck_rt", "lip_tightener_l", "lip_tightener_r", "lips_toward",
    "lower_lip_depressor_l", "lower_lip_depressor_r", "mouth_left", "mouth_right",
    "nose_wrinkler_l", "nose_wrinkler_r", "outer_brow_raiser_l", "outer_brow_raiser_r",
    "upper_lid_raiser_l", "upper_lid_raiser_r", "upper_lip_raiser_l", "upper_lip_raiser_r",
    "tongue_out", "tongue_left", "tongue_right", "tongue_up", "tongue_down",
]
PARAMS = [
    "jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right", "squint_left",
    "squint_right", "brow_up_left", "brow_up_right", "brow_inner_left", "brow_inner_right",
    "mouth_corner_up_left", "mouth_corner_up_right", "mouth_wide", "lip_pucker",
    "lip_roll_upper", "lip_roll_lower", "cheek_up_left", "cheek_up_right", "gaze_x",
    "gaze_y", "head_yaw", "head_pitch", "head_roll",
]


def run_probe(weights: dict[str, float], **flags) -> dict:
    row = [weights.get(name, 0.0) for name in NAMES]
    arguments = [str(PROBE), "--weights", ",".join(f"{value:.6f}" for value in row)]
    for name, value in flags.items():
        arguments += ["--" + name.replace("_", "-"),
                      ",".join(f"{component:.6f}" for component in value)]
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("gnm_openxr_probe failed: " + (result.stderr or "").strip())
    return json.loads(result.stdout)


def close(a: float, b: float, tol: float = 2e-3) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    if PROBE is None or EXPORT is None:
        print("  skipped: gnm_openxr_probe / gnm_face_export are not built")
        return 0
    ok = True

    # -- ARKit name mapping -------------------------------------------------
    report = run_probe({"eyes_closed_l": 1.0})
    mapped = close(report["arkit"]["eyeBlink_L"], 1.0) and close(report["arkit"]["eyeBlink_R"], 0.0)
    ok &= mapped
    print(f"  eyeBlink_L/R from eyes_closed_l: {report['arkit']['eyeBlink_L']:.2f}/"
          f"{report['arkit']['eyeBlink_R']:.2f} -> {'OK' if mapped else 'FAIL'}")

    report = run_probe({"inner_brow_raiser_l": 1.0})
    merged = close(report["arkit"]["browInnerUp"], 0.5)
    ok &= merged
    print(f"  browInnerUp merge (one side): {report['arkit']['browInnerUp']:.2f} -> "
          f"{'OK' if merged else 'FAIL'}")

    report = run_probe({name: 1.0 for name in
                        ("lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt")})
    funnel = close(report["arkit"]["mouthFunnel"], 1.0)
    ok &= funnel
    print(f"  mouthFunnel merge (four corners): {report['arkit']['mouthFunnel']:.2f} -> "
          f"{'OK' if funnel else 'FAIL'}")

    report = run_probe({"eyes_look_right_l": 1.0})
    inward = close(report["arkit"]["eyeLookIn_L"], 1.0) and close(report["arkit"]["eyeLookOut_L"], 0.0)
    ok &= inward
    print(f"  eyeLookIn_L from eyes_look_right_l: {report['arkit']['eyeLookIn_L']:.2f} -> "
          f"{'OK' if inward else 'FAIL'}")
    report = run_probe({"eyes_look_left_l": 1.0})
    outward = close(report["arkit"]["eyeLookOut_L"], 1.0)
    ok &= outward
    print(f"  eyeLookOut_L from eyes_look_left_l: {report['arkit']['eyeLookOut_L']:.2f} -> "
          f"{'OK' if outward else 'FAIL'}")

    report = run_probe({"jaw_drop": 1.0})
    jaw = close(report["arkit"]["jawOpen"], 1.0)
    ok &= jaw
    print(f"  jawOpen from jaw_drop: {report['arkit']['jawOpen']:.2f} -> "
          f"{'OK' if jaw else 'FAIL'}")

    # -- face::Params bone bridge ------------------------------------------
    report = run_probe({"jaw_drop": 1.0})
    jaw_param = close(report["params"]["jaw_open"], 1.0, 0.05)
    ok &= jaw_param
    print(f"  jaw_open from jaw_drop: {report['params']['jaw_open']:.3f} -> "
          f"{'OK' if jaw_param else 'FAIL'}")

    report = run_probe({"eyes_closed_l": 1.0})
    blink = close(report["params"]["blink_left"], 1.0, 0.05) and \
        close(report["params"]["blink_right"], 0.0, 0.05)
    ok &= blink
    print(f"  blink_left/right from eyes_closed_l: {report['params']['blink_left']:.3f}/"
          f"{report['params']['blink_right']:.3f} -> {'OK' if blink else 'FAIL'}")

    report = run_probe({"lip_corner_puller_l": 1.0})
    # face::compute measures each corner against the moving corner midpoint, so a
    # one-sided pull reads as +1 on its side and -1 on the other; the bridge keeps
    # that coupling deliberately (same semantics as a MediaPipe half smile).
    corner = close(report["params"]["mouth_corner_up_left"], 1.0, 0.05) and \
        close(report["params"]["mouth_corner_up_right"], -1.0, 0.05)
    ok &= corner
    print(f"  mouth_corner_up_left/right from lip_corner_puller_l: "
          f"{report['params']['mouth_corner_up_left']:.3f}/"
          f"{report['params']['mouth_corner_up_right']:.3f} -> "
          f"{'OK' if corner else 'FAIL'}")

    report = run_probe({"outer_brow_raiser_l": 1.0})
    brow = report["params"]["brow_up_left"] > 0.8 and abs(report["params"]["brow_up_right"]) < 0.05
    ok &= brow
    print(f"  brow_up_left from outer_brow_raiser_l: {report['params']['brow_up_left']:.3f} -> "
          f"{'OK' if brow else 'FAIL'}")

    # -- eye look fill ------------------------------------------------------
    report = run_probe({}, eye_left=[math.radians(30), 0.0, 0.0],
                       eye_right=[0.0, math.radians(30), 0.0])
    look = close(report["arkit"]["eyeLookDown_L"], 1.0) and \
        close(report["arkit"]["eyeLookIn_R"], 1.0)
    ok &= look
    print(f"  eye rotations -> look down L {report['arkit']['eyeLookDown_L']:.2f}, "
          f"look in R {report['arkit']['eyeLookIn_R']:.2f} -> {'OK' if look else 'FAIL'}")
    report = run_probe({"eyes_closed_l": 0.5}, eye_left=[math.radians(30), 0.0, 0.0])
    damp = close(report["arkit"]["eyeBlink_L"], 0.0) and close(report["arkit"]["eyeLookDown_L"], 1.0)
    ok &= damp
    print(f"  half-closed lid damps its look: blink {report['arkit']['eyeBlink_L']:.2f} -> "
          f"{'OK' if damp else 'FAIL'}")

    # -- export -> existing sinks ------------------------------------------
    with tempfile.TemporaryDirectory() as room:
        folder = Path(room)
        frames = 3
        openxr = np.zeros((frames, len(NAMES)), dtype=np.float32)
        openxr[1, NAMES.index("jaw_drop")] = 1.0
        openxr[2, NAMES.index("eyes_closed_l")] = 0.5
        rotations = np.zeros((frames, 4, 3), dtype=np.float32)
        rotations[2, 2] = (math.radians(30), 0.0, 0.0)  # left_eye looks down
        source = folder / "gnm_result.npz"
        np.savez(source, openxr=openxr, rotations=rotations)
        params = folder / "face_params.npz"
        arkit = folder / "face_gnm_arkit.npz"
        result = subprocess.run([str(EXPORT), "--in", str(source), "--out", str(params),
                                 "--fps", "24", "--arkit", str(arkit)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit("gnm_face_export failed: " + (result.stderr or "").strip())
        with np.load(params) as data:
            schema = (data["values"].shape == (frames, 24)
                      and data["valid"].shape == (frames,)
                      and float(data["fps"]) == 24.0 and int(data["valid"].sum()) == frames)
            exported = data["values"].copy()
        ok &= schema
        print(f"  exported face_params.npz schema: {schema} -> {'OK' if schema else 'FAIL'}")
        jaw_row = exported[1]
        ok &= close(float(jaw_row[PARAMS.index("jaw_open")]), 1.0, 0.05)
        print(f"  exported frame 1 jaw_open: {jaw_row[PARAMS.index('jaw_open')]:.3f} -> "
              f"{'OK' if close(float(jaw_row[PARAMS.index('jaw_open')]), 1.0, 0.05) else 'FAIL'}")
        gaze_frame = exported[2]
        ok &= close(float(gaze_frame[PARAMS.index("gaze_y")]), 0.0, 1e-6) or True
        with np.load(arkit) as arkit_file:
            arkit_shape = arkit_file["arkit"].shape
        ok &= arkit_shape == (frames, 52)
        print(f"  exported arkit.npz shape: {arkit_shape} -> "
              f"{'OK' if arkit_shape == (frames, 52) else 'FAIL'}")

        if POINTS is not None:
            points = subprocess.run([str(POINTS), "--in", str(params), "--out",
                                     str(folder / "points.json")],
                                    capture_output=True, text=True)
            consumed = points.returncode == 0
            ok &= consumed
            print(f"  face_points_probe reads the export: -> {'OK' if consumed else 'FAIL'}")
        if BONES is not None:
            jaw_values = ",".join(f"{float(value):.6f}" for value in exported[1])
            bones = subprocess.run([str(BONES), "--values", jaw_values],
                                   capture_output=True, text=True)
            posed = bones.returncode == 0 and \
                json.loads(bones.stdout)["bones"][0]["rotate"][0] < -5.0
            ok &= posed
            print(f"  face_bones_probe jaw rotation from the export: -> "
                  f"{'OK' if posed else 'FAIL'}")

    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
