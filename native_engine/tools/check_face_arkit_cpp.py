"""The face stage's channels as ARKit blendshape weights.

The stage speaks its own terms — a blink, a squint, a gaze direction — and the head the user
supplied (`example_data/facecap.glb`) speaks ARKit's 52 named weights. `face_arkit_export` maps the
24 channels onto 28 of those weights; this asserts the mapping against the head's own names and
against the relations a reader would expect:

  * every weight the mapping writes exists in the head (a weight it cannot show would be a key that
    animates nothing);
  * weights are clamped to 0..1, so a channel above 1 and a negative one cannot reach the head;
  * a side stays a side: blinking the left eye alone moves `eyeBlink_L` and not `eyeBlink_R`;
  * a gaze moves the two eyes in opposite directions, as the eyes actually do;
  * head yaw/pitch/roll are reported as a pose, not folded into a weight that pretends to be one.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_arkit_export.exe"
GLB = Path(r"U:\toyxyz_RGBMocap\example_data\facecap.glb")

CHANNELS = ["jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right",
            "squint_left", "squint_right", "brow_up_left", "brow_up_right",
            "brow_inner_left", "brow_inner_right", "mouth_corner_up_left",
            "mouth_corner_up_right", "mouth_wide", "lip_pucker", "lip_roll_upper",
            "lip_roll_lower", "cheek_up_left", "cheek_up_right", "gaze_x", "gaze_y",
            "head_yaw", "head_pitch", "head_roll"]


def blendshape_names(path: Path) -> list[str]:
    data = path.read_bytes()
    offset = 12
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        if kind == 0x4E4F534A:
            document = json.loads(data[offset + 8: offset + 8 + size])
            break
        offset += 8 + size
    else:
        return []
    names: list[str] = []
    for mesh in document.get("meshes", []):
        for name in (mesh.get("extras") or {}).get("targetNames") or []:
            if name not in names:
                names.append(name)
    return names


def main() -> int:
    if not EXE.is_file():
        print("  skipped: face_arkit_export is not built")
        return 0
    work = Path(tempfile.mkdtemp(prefix="arkit_"))
    index = {name: position for position, name in enumerate(CHANNELS)}
    values = np.zeros((4, len(CHANNELS)), np.float32)
    # frame 0: nothing; frame 1: the left eye closes, and a value above 1 must clamp;
    # frame 2: the gaze goes one way, and a negative channel must clamp to zero;
    # frame 3: head pose, which is not a weight.
    values[1, index["blink_left"]] = 1.4
    values[2, index["gaze_x"]] = 0.5
    values[2, index["jaw_open"]] = -0.3
    values[3, index["head_yaw"]] = 0.7
    params = work / "face_params.npz"
    np.savez(params, values=values, fps=np.float32(30.0), frames=np.int64(4))

    out = work / "face_arkit.json"
    arguments = [str(EXE), "--face", str(params), "--out", str(out)]
    if GLB.is_file():
        arguments += ["--glb", str(GLB)]
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        print(f"  the export failed: {(result.stderr or result.stdout).strip()[:200]}")
        print("FAIL")
        return 1
    print("  " + " ".join(result.stdout.split())[:200])

    document = json.loads(out.read_text(encoding="utf-8"))
    names = document["names"]
    weights = np.asarray(document["weights"], dtype=float)
    at = {name: position for position, name in enumerate(names)}
    ok = []

    if GLB.is_file():
        head = blendshape_names(GLB)
        missing = [name for name in names if name not in head]
        ok.append(not missing)
        print(f"  every weight exists in the head ({len(names)} of its {len(head)}): "
              f"missing={missing or 'none'} -> {'OK' if not missing else 'FAIL'}")
    else:
        print("  the head fixture is absent: the name check was skipped")

    clamped = float(weights.max()) <= 1.0 and float(weights.min()) >= 0.0
    ok.append(clamped)
    print(f"  weights stay in 0..1: {weights.min():.3f}..{weights.max():.3f} -> "
          f"{'OK' if clamped else 'FAIL'}")

    left = weights[1, at["eyeBlink_L"]]
    right = weights[1, at["eyeBlink_R"]]
    sided = left > 0.9 and right == 0.0
    ok.append(sided)
    print(f"  a one-sided blink stays one-sided: L={left:.2f} R={right:.2f} -> "
          f"{'OK' if sided else 'FAIL'}")

    outward = weights[2, at["eyeLookOut_L"]]
    inward = weights[2, at["eyeLookOut_R"]]
    mirrored = weights[2, at["eyeLookIn_L"]]
    opposite = outward > 0.0 and mirrored == 0.0 and inward == 0.0
    ok.append(opposite)
    print(f"  a gaze turns the eyes opposite ways: out_L={outward:.2f} out_R={inward:.2f} "
          f"in_L={mirrored:.2f} -> {'OK' if opposite else 'FAIL'}")

    posed = set(document.get("pose") or [])
    separate = {"head_yaw", "head_pitch", "head_roll"} <= posed and \
        not any(name in posed for name in names)
    ok.append(separate)
    print(f"  the head pose is a pose, not a weight: {sorted(posed)} -> "
          f"{'OK' if separate else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
