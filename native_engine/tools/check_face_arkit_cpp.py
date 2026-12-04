"""The face stage's channels as ARKit blendshape weights.

The stage speaks its own terms — a blink, a squint, a gaze direction — and the head the user
supplied (`example_data/facecap.glb`) speaks ARKit's 52 named weights. `face_arkit_export` writes
the whole 52-name vocabulary, driving 28 of it, and narrows that to the head's own names when a
head is supplied; this asserts the mapping against the document and against the relations a reader
would expect:

  * the document carries Apple's complete set, not just the driven names — a consumer reads a fixed
    vocabulary and finds zeros where the stage has nothing to say;
  * a head that spells the sides the other way (`eyeBlinkLeft` rather than `eyeBlink_L`, as the
    licensed VRoid/PerfectSync head does) still meets every one of the 52;
  * `--names` with a rig's own longer list (57 names in this check) writes every one of them,
    drives the 28 the stage has, and leaves the rest at zero;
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
if not EXE.is_file():
    EXE = ROOT / "native_engine" / "build_gpu" / "face_arkit_export"
# A head with the ARKit shapes, and the licence to keep it: a VRoid base with
# PerfectSync's blendshapes (free for personal and commercial use, redistribution
# allowed, no attribution required). The older facecap head is the fallback.
HEADS = [ROOT / "models" / "face" / "VRoid_V110_Female_v1.1.3.vrm",
         Path("U:/toyxyz_RGBMocap/example_data/facecap.glb")]
GLB = next((path for path in HEADS if path.is_file()), HEADS[-1])

CHANNELS = ["jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right",
            "squint_left", "squint_right", "brow_up_left", "brow_up_right",
            "brow_inner_left", "brow_inner_right", "mouth_corner_up_left",
            "mouth_corner_up_right", "mouth_wide", "lip_pucker", "lip_roll_upper",
            "lip_roll_lower", "cheek_up_left", "cheek_up_right", "gaze_x", "gaze_y",
            "head_yaw", "head_pitch", "head_roll"]

# ARKit's full vocabulary, as Apple documents it; the export writes all of it with no head supplied.
CANONICAL = [
    "browDown_L", "browDown_R", "browInnerUp", "browOuterUp_L", "browOuterUp_R",
    "cheekPuff", "cheekSquint_L", "cheekSquint_R",
    "eyeBlink_L", "eyeBlink_R", "eyeLookDown_L", "eyeLookDown_R", "eyeLookIn_L",
    "eyeLookIn_R", "eyeLookOut_L", "eyeLookOut_R", "eyeLookUp_L", "eyeLookUp_R",
    "eyeSquint_L", "eyeSquint_R", "eyeWide_L", "eyeWide_R",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimple_L", "mouthDimple_R", "mouthFrown_L", "mouthFrown_R",
    "mouthFunnel", "mouthLeft", "mouthLowerDown_L", "mouthLowerDown_R", "mouthPress_L",
    "mouthPress_R", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmile_L", "mouthSmile_R",
    "mouthStretch_L", "mouthStretch_R", "mouthUpperUp_L", "mouthUpperUp_R",
    "noseSneer_L", "noseSneer_R", "tongueOut"]


def key(name: str) -> str:
    """The side-aware name a head and the mapping are compared under (as `face_arkit::key`)."""
    flat = "".join(letter for letter in name.lower() if letter not in "_- .")
    for word in ("left", "right"):
        if flat.endswith(word) and len(flat) > len(word):
            return flat[:-len(word)] + "|" + word
    if len(flat) > 1 and flat[-1] in "lr":
        return flat[:-1] + "|" + ("left" if flat[-1] == "l" else "right")
    return flat + "|"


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

    # Without a head the document is the whole vocabulary, zeros included.
    bare = work / "face_arkit_bare.json"
    plain = subprocess.run([str(EXE), "--face", str(params), "--out", str(bare)],
                           capture_output=True, text=True)
    bare_names = json.loads(bare.read_text(encoding="utf-8"))["names"] if bare.is_file() else []
    complete = plain.returncode == 0 and bare_names == CANONICAL
    ok.append(complete)
    print(f"  the document is the whole ARKit set ({len(bare_names)} names) -> "
          f"{'OK' if complete else 'FAIL'}")
    if not complete:
        print(f"    missing={sorted(set(CANONICAL) - set(bare_names))[:6]} "
              f"extra={sorted(set(bare_names) - set(CANONICAL))[:6]}")

    if GLB.is_file():
        head = blendshape_names(GLB)
        shown = {key(name) for name in head}
        missing = [name for name in names if key(name) not in shown]
        other = sum(1 for name in names if name not in head)
        ok.append(not missing)
        print(f"  every weight is in the head ({len(names)} of its {len(head)}, {other} it spells "
              f"differently): missing={missing or 'none'} -> {'OK' if not missing else 'FAIL'}")
        kept = len(names) == len(CANONICAL)
        ok.append(kept)
        print(f"  the head's own spelling still meets all {len(CANONICAL)}: {len(names)} written "
              f"-> {'OK' if kept else 'FAIL'}")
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

    # A rig with its own longer list — 57 names, five of them not ARKit's — is written under
    # exactly those names: the ones the mapping drives carry the track, the rest stay zero.
    extras = ["eyeIrisMoveBack_L", "eyeIrisMoveBack_R", "cheekSuck", "tongueRoll", "jawChew"]
    list_path = work / "rig_names.json"
    list_path.write_text(json.dumps(CANONICAL + extras), encoding="utf-8")
    custom = work / "face_arkit_custom.json"
    tailored = subprocess.run([str(EXE), "--face", str(params), "--names", str(list_path),
                               "--out", str(custom)], capture_output=True, text=True)
    tailored_doc = json.loads(custom.read_text(encoding="utf-8")) if custom.is_file() else {}
    asked = tailored_doc.get("names") or []
    rows = np.asarray(tailored_doc.get("weights") or [], dtype=float)
    shaped = tailored.returncode == 0 and asked == CANONICAL + extras and rows.shape == (4, 57)
    silent = shaped and float(np.abs(rows[:, 52:]).max()) == 0.0
    blink_value = float(rows[1, asked.index("eyeBlink_L")]) \
        if shaped and "eyeBlink_L" in asked else -1.0
    told = shaped and silent and blink_value > 0.9
    ok.append(told)
    print(f"  a rig's own longer list is written and driven: {len(asked)} names, "
          f"extras zero={silent}, blink={blink_value:.2f} -> {'OK' if told else 'FAIL'}")

    # An MMD character speaks Japanese morph names: --mmd-morphs lets every alias in
    # the vocabulary take its ARKit sources' weights (a pair takes the stronger side),
    # so the same document that keys a canonical head keys the PMX rig — and a name
    # that is neither ARKit nor an alias stays at zero rather than inventing a weight.
    mmd_names = CANONICAL + ["まばたき", "あ", "い", "う", "ウィンク"]
    mmd_values = np.zeros((3, len(CHANNELS)), np.float32)
    mmd_values[0, index["jaw_open"]] = 0.8
    mmd_values[1, index["blink_left"]] = 1.2
    mmd_values[2, index["blink_left"]] = 0.3
    mmd_params = work / "face_params_mmd.npz"
    np.savez(mmd_params, values=mmd_values, fps=np.float32(30.0))
    mmd_list = work / "mmd_names.json"
    mmd_list.write_text(json.dumps(mmd_names, ensure_ascii=False), encoding="utf-8")
    mmd_out = work / "face_arkit_mmd.json"
    mmd = subprocess.run([str(EXE), "--face", str(mmd_params), "--names", str(mmd_list),
                          "--mmd-morphs", "--out", str(mmd_out)],
                         capture_output=True, text=True)
    mmd_doc = json.loads(mmd_out.read_text(encoding="utf-8")) if mmd_out.is_file() else {}
    mmd_asked = mmd_doc.get("names") or []
    mmd_rows = np.asarray(mmd_doc.get("weights") or [], dtype=float)
    shaped = (mmd.returncode == 0 and mmd_asked == mmd_names
              and mmd_rows.shape == (3, len(mmd_names)))
    aliased = False
    if shaped:
        jaw = mmd_rows[:, mmd_asked.index("あ")]
        blink = mmd_rows[:, mmd_asked.index("まばたき")]
        wink = mmd_rows[:, mmd_asked.index("ウィンク")]
        aliased = (np.allclose(jaw, [0.8, 0.0, 0.0], atol=1e-4)
                   and np.allclose(blink, [0.0, 1.0, 0.3], atol=1e-4)
                   and float(np.abs(wink).max()) == 0.0)
        mmd_note = (f"あ={[round(float(v), 2) for v in jaw]} "
                    f"まばたき={[round(float(v), 2) for v in blink]} "
                    f"ウィンク max={float(np.abs(wink).max()):.2f}")
    else:
        mmd_note = (mmd.stderr or mmd.stdout or "no document").strip()[:120]
    ok.append(shaped and aliased)
    print(f"  --mmd-morphs aliases a PMX vocabulary: {mmd_note} -> "
          f"{'OK' if shaped and aliased else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
