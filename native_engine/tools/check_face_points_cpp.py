"""Driver points: the face layer's second sink, from the same drives as the bones.

A rig that already owns its facial controls has no room for twenty more bones, so the same
parameter layer is also offered as named points in the head's frame — offsets in
interocular distances, one keyed position per frame. The drive table is `face_bones`'s, so
a project can switch sinks between runs without recapturing, and the neutral frame, the
held frame and the missing frame all have to mean what they mean for the bones.

What this checks, on artifacts whose parameters it sets:

  * the document's schema, fps, space, parent, and one point per expression bone, unique;
  * a neutral parameter set puts every point exactly at its rest position;
  * a left blink moves the left lid and leaves the right lid *and* everything else alone —
    the point layer is a sink, so it must not smear one value over the face;
  * a held frame repeats the previous frame's positions bit for bit, a held frame with
    nothing to hold reports the rest instead of inventing one, and a missing frame is rest;
  * the head quaternion is normalised and carries the basis it was given;
  * the same take produces the same document twice.

usage: check.cmd check_face_points_cpp.py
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
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_points_probe.exe"
NAMES = ("jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right", "squint_left",
         "squint_right", "brow_up_left", "brow_up_right", "brow_inner_left",
         "brow_inner_right", "mouth_corner_up_left", "mouth_corner_up_right", "mouth_wide",
         "lip_pucker", "lip_roll_upper", "lip_roll_lower", "cheek_up_left", "cheek_up_right",
         "gaze_x", "gaze_y", "head_yaw", "head_pitch", "head_roll")


def run(room: Path, tag: str, values: np.ndarray, valid: np.ndarray, head=None):
    source = room / f"{tag}.npz"
    out = room / f"{tag}.json"
    payload = {"values": values.astype(np.float32), "valid": valid.astype(np.uint8),
               "fps": np.array([30.0])}
    if head is not None:
        payload["head"] = head.astype(np.float32)
    np.savez(source, **payload)
    result = subprocess.run([str(EXE), "--in", str(source), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"face_points failed ({tag}):\n" + (result.stderr or "").strip())
    return json.loads(out.read_text(encoding="utf-8"))


def frame_values(count: int, **overrides) -> np.ndarray:
    row = np.zeros(len(NAMES), dtype=np.float64)
    for key, value in overrides.items():
        row[NAMES.index(key)] = value
    return np.tile(row, (count, 1))


def point_index(document: dict, name: str) -> int:
    return [entry["name"] for entry in document["points"]].index(name)


def main() -> int:
    if not EXE.is_file():
        print("  skipped: face_points_probe is not built")
        return 0
    ok = True
    with tempfile.TemporaryDirectory(prefix="face-points-") as folder:
        room = Path(folder)

        neutral = run(room, "neutral", frame_values(3), np.ones(3))
        schema = (neutral.get("schema") == "rgbmocap.facepoints/1"
                  and abs(float(neutral["fps"]) - 30.0) < 1e-6
                  and neutral.get("space") == "head_local"
                  and neutral.get("parent") == "Head")
        names = [entry["name"] for entry in neutral["points"]]
        counted = len(names) == 20 and len(set(names)) == 20 and "jaw" in names
        ok &= schema and counted
        print(f"  the document: schema {neutral.get('schema')!r}, {len(names)} unique points "
              f"-> {'OK' if schema and counted else 'FAIL'}")

        rest = {entry["name"]: np.array(entry["rest"], float) for entry in neutral["points"]}
        flat = all(np.allclose(np.array(frame["t"][index]), rest[name], atol=0.0)
                   for frame in neutral["frames"]
                   for index, name in enumerate(names))
        ok &= flat
        print(f"  a neutral take sits exactly on the rest points -> {'OK' if flat else 'FAIL'}")

        # Only the left lid may move: the sink must not smear one value across the face.
        blink = run(room, "blink", frame_values(2, blink_left=1.0), np.ones(2))
        left = np.array(blink["frames"][1]["t"][point_index(blink, "lidUpper.L")])
        right = np.array(blink["frames"][1]["t"][point_index(blink, "lidUpper.R")])
        moved = float(np.linalg.norm(left - rest["lidUpper.L"]))
        untouched = [name for name in ("lidUpper.R", "jaw", "browInner.L", "browInner.R")
                     if name in names]
        still = all(
            np.allclose(np.array(blink["frames"][1]["t"][names.index(name)]), rest[name],
                        atol=0.0)
            for name in untouched)
        localised = moved > 0.1 and still
        ok &= localised
        print(f"  a left blink moves the left lid by {moved:.3f} and nothing else -> "
              f"{'OK' if localised else 'FAIL'}")

        # Held repeats what was tracked; a held frame with nothing tracked is rest; a missing
        # frame is rest. Neither may invent a pose.
        states = run(room, "states", frame_values(4, blink_left=1.0),
                     np.array([0, 1, 2, 0], dtype=np.uint8))
        labels = list(states["state"])
        missing_rest = np.allclose(np.array(states["frames"][0]["t"]),
                                   np.array([rest[name] for name in names]), atol=0.0)
        held_repeat = np.array_equal(np.array(states["frames"][2]["t"]),
                                     np.array(states["frames"][1]["t"]))
        last_rest = np.allclose(np.array(states["frames"][3]["t"]),
                                np.array([rest[name] for name in names]), atol=0.0)
        semantics = (labels == ["missing", "tracked", "held", "missing"] and missing_rest
                     and held_repeat and last_rest)
        ok &= semantics
        print(f"  states {labels}: missing=rest, held repeats, missing again=rest -> "
              f"{'OK' if semantics else 'FAIL'}")

        # A held frame that has nothing behind it reports the rest rather than a guess.
        orphan = run(room, "orphan", frame_values(2, blink_left=1.0),
                     np.array([2, 1], dtype=np.uint8))
        orphan_rest = np.allclose(np.array(orphan["frames"][0]["t"]),
                                  np.array([rest[name] for name in names]), atol=0.0)
        ok &= orphan_rest
        print(f"  a held frame with nothing to hold is rest -> "
              f"{'OK' if orphan_rest else 'FAIL'}")

        # The head channel: a quarter turn about Y as the basis, reported as a unit
        # quaternion that turns (0,0,1) onto (1,0,0).
        turn = np.array([[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0]], dtype=np.float64)
        headed = run(room, "head", frame_values(1), np.ones(1), head=turn)
        q = np.array(headed["frames"][0]["q"], float)
        turned = np.array([2.0 * (q[0] * q[2] + q[1] * q[3]),
                           2.0 * (q[1] * q[2] - q[0] * q[3]),
                           1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1])])
        head_ok = abs(float(np.linalg.norm(q)) - 1.0) < 1e-6 and np.allclose(
            turned, [1.0, 0.0, 0.0], atol=1e-6)
        ok &= head_ok
        print(f"  the head basis becomes a unit quaternion: |q|={np.linalg.norm(q):.6f}, "
              f"z->x {np.round(turned, 3).tolist()} -> {'OK' if head_ok else 'FAIL'}")

        again = run(room, "repeat", frame_values(3), np.ones(3))
        deterministic = json.dumps(again, sort_keys=True) == json.dumps(neutral,
                                                                        sort_keys=True)
        ok &= deterministic
        print(f"  the same take writes the same document -> "
              f"{'OK' if deterministic else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
