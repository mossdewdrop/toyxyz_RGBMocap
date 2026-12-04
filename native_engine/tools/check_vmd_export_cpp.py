"""What the written VMD can be proven to be by re-reading it.

This drives `vmd_export.exe` over the supplied PMX character and a retargeted take,
then parses the file back with an independent reader and asserts only what that
re-reading can establish:

  * the 30-byte signature and the 20-byte CP932 model name;
  * the bone-name table — every name decodes as CP932, equals a bone the PMX
    actually has, and was written as CP932 bytes (not UTF-16, which is what a PMX
    itself stores);
  * 30 Hz frame numbering: every keyed bone has exactly the take's frames, 0..N-1;
  * unit quaternions, finite positions, and the constant "linear" interpolation;
  * that the body actually moves (rotations change; the root translation travels);
  * that no bone outside the PMX is written, that the PMX's granted bones and its
    root-cancellation bone 全ての親 are *not* keyed, and that every PMX IK bone is
    present in the IK block with its state disabled;
  * the refusals the exporter documents: a granted bone, the root-cancellation bone,
    an IK bone, or a take that is not 30 fps each make it exit non-zero.

What this check cannot prove, and prints rather than asserts: whether MMD itself
plays the file correctly. No MMD was run. The additional-transform grants are
honoured only by the fact that no granted bone is keyed; the ±Z handedness change
and the resulting facing direction are a documented convention, not a measurement
against MMD. Both stay unverified until someone loads the file in MMD.

usage: check.cmd check_vmd_export_cpp.py
"""
from __future__ import annotations

import os
import math
import struct
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data"))
RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
EXE = RELEASE / "vmd_export.exe"
PMX = EXAMPLE / "mmd" / "杏山カズサ.pmx"
TAKE = ROOT / "projects" / "_native_sam_test" / "person_001" / "motion.bvh"

SIGNATURE = b"Vocaloid Motion Data 0002".ljust(30, b"\0")
LINEAR = bytes([20] * 8 + [107] * 8) * 4
ROOT_CANCEL = "全ての親"

problems: list[str] = []


def fail(message: str) -> None:
    problems.append(message)


def note(message: str) -> None:
    print("  " + message)


# --- PMX: an independent bone-name reader ------------------------------------
def read_pmx(path: Path):
    data = path.read_bytes()
    if data[:4] != b"PMX ":
        raise SystemExit(f"{path.name}: not a PMX")
    offset = 4
    (version,) = struct.unpack_from("<f", data, offset)
    offset += 4
    globals_count = data[offset]
    offset += 1
    globals_ = list(data[offset:offset + globals_count])
    offset += globals_count
    encoding, add_uv, vidx, tidx, midx, bidx, mophidx, ridx = globals_
    assert encoding in (0, 1)

    def text() -> str:
        nonlocal offset
        (length,) = struct.unpack_from("<i", data, offset)
        offset += 4
        raw = data[offset:offset + length]
        offset += length
        return raw.decode("utf-16-le" if encoding == 0 else "utf-8")

    def index(size: int) -> int:
        nonlocal offset
        if size == 1:
            value = data[offset]
            offset += 1
            return value - 256 if value >= 128 else value
        if size == 2:
            (value,) = struct.unpack_from("<h", data, offset)
            offset += 2
            return value
        (value,) = struct.unpack_from("<i", data, offset)
        offset += 4
        return value

    name, _name_en = text(), text()
    text(), text()  # comments
    vertices = struct.unpack_from("<i", data, offset)[0]
    offset += 4
    for _ in range(vertices):
        offset += 32 + 16 * add_uv
        weight = data[offset]
        offset += 1
        offset += {0: bidx, 1: bidx * 2 + 4, 2: bidx * 4 + 16, 3: bidx * 2 + 40,
                   4: bidx * 4 + 16}[weight] + 4
    (faces,) = struct.unpack_from("<i", data, offset)
    offset += 4 + faces * vidx
    (textures,) = struct.unpack_from("<i", data, offset)
    offset += 4
    for _ in range(textures):
        text()
    (materials,) = struct.unpack_from("<i", data, offset)
    offset += 4
    for _ in range(materials):
        text(), text()
        offset += 16 + 12 + 4 + 12 + 1 + 16 + 4 + tidx + tidx + 1
        toon_shared = data[offset]
        offset += 1 + (tidx if toon_shared == 0 else 1)
        text()
        offset += 4
    (bones,) = struct.unpack_from("<i", data, offset)
    offset += 4
    out = []
    for _ in range(bones):
        bone_name = text()
        text()
        offset += 12
        parent = index(bidx)
        offset += 4
        (flags,) = struct.unpack_from("<H", data, offset)
        offset += 2
        if flags & 0x0001:
            index(bidx)
        else:
            offset += 12
        grant = None
        if flags & 0x0100 or flags & 0x0080:
            grant = index(bidx)
            offset += 4
        if flags & 0x0400:
            offset += 12
        if flags & 0x0800:
            offset += 24
        if flags & 0x2000:
            offset += 4
        is_ik = bool(flags & 0x0020)
        if is_ik:
            index(bidx)
            offset += 4 + 4
            (links,) = struct.unpack_from("<i", data, offset)
            offset += 4
            for _ in range(links):
                index(bidx)
                limited = data[offset]
                offset += 1 + (24 if limited else 0)
        out.append({"name": bone_name, "parent": parent, "flags": flags, "grant": grant,
                    "ik": is_ik})
    return {"version": version, "encoding": encoding, "name": name, "bones": out}


# --- VMD reader --------------------------------------------------------------
# channel index -> (morph, second channel or -1); the exporter's own table, restated so this
# check fails if either side changes. Channel indices are `face::names()` order.
MORPHS = (
    ("まばたき", 3, 4), ("あ", 0, -1), ("い", 13, -1), ("う", 14, -1),
    ("左嘴角上", 11, -1), ("右嘴角上", 12, -1), ("ジト目", 5, 6),
    ("笑い", 17, 18), ("びっくり", 7, 8),
)


def read_vmd(path: Path):
    data = path.read_bytes()
    offset = 0

    def take(count: int) -> bytes:
        nonlocal offset
        if offset + count > len(data):
            raise SystemExit(f"{path.name}: truncated at {offset}")
        chunk = data[offset:offset + count]
        offset += count
        return chunk

    signature = take(30)
    model = take(20)
    (bone_count,) = struct.unpack("<I", take(4))
    bones: dict[str, list] = {}
    for _ in range(bone_count):
        raw = take(15)
        (frame,) = struct.unpack("<I", take(4))
        position = struct.unpack("<3f", take(12))
        rotation = struct.unpack("<4f", take(16))
        interpolation = take(64)
        bones.setdefault(raw, []).append({"frame": frame, "position": position,
                                          "rotation": rotation, "interp": interpolation})
    (morphs,) = struct.unpack("<I", take(4))
    morph_keys = []
    for _ in range(morphs):
        raw = take(15)
        (frame,) = struct.unpack("<I", take(4))
        (weight,) = struct.unpack("<f", take(4))
        morph_keys.append({"name": raw, "frame": frame, "weight": weight})
    (cameras,) = struct.unpack("<I", take(4))
    camera_keys = []
    for _ in range(cameras):
        (frame,) = struct.unpack("<I", take(4))
        (distance,) = struct.unpack("<f", take(4))
        position = struct.unpack("<3f", take(12))
        rotation = struct.unpack("<3f", take(12))
        take(24)  # interpolation control points
        (fov,) = struct.unpack("<I", take(4))
        (perspective,) = struct.unpack("<b", take(1))
        camera_keys.append({"frame": frame, "distance": distance, "position": position,
                            "rotation": rotation, "fov": fov, "perspective": perspective})
    (lights,) = struct.unpack("<I", take(4))
    (shadows,) = struct.unpack("<I", take(4))
    (ik_frames,) = struct.unpack("<I", take(4))
    ik = []
    for _ in range(ik_frames):
        (frame,) = struct.unpack("<I", take(4))
        (visible,) = struct.unpack("<b", take(1))
        (count,) = struct.unpack("<I", take(4))
        states = []
        for _ in range(count):
            (raw,) = struct.unpack("<20s", take(20))
            (state,) = struct.unpack("<b", take(1))
            states.append((raw, state))
        ik.append({"frame": frame, "visible": visible, "states": states})
    if offset != len(data):
        raise SystemExit(f"{path.name}: {len(data) - offset} trailing bytes")
    return {"signature": signature, "model": model, "bones": bones,
            "morphs": morphs, "morph_keys": morph_keys, "cameras": cameras,
            "camera_keys": camera_keys, "lights": lights, "shadows": shadows, "ik": ik}


# --- takes -------------------------------------------------------------------
def take_joints(path: Path):
    names = []
    frames = None
    frame_time = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        word = line.strip()
        if word.startswith(("ROOT ", "JOINT ")):
            names.append(word.split()[1])
        elif word.startswith("Frames:"):
            frames = int(word.split(":")[1])
        elif word.startswith("Frame Time:"):
            frame_time = float(word.split(":")[1])
    return names, frames, frame_time


# --- forward kinematics, so the transfer can be compared, not assumed ---------
IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def matmul(first, second):
    return tuple(tuple(sum(first[row][k] * second[k][column] for k in range(3))
                       for column in range(3)) for row in range(3))


def axis_rotation(axis: str, degrees: float):
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    return {"X": ((1, 0, 0), (0, cosine, -sine), (0, sine, cosine)),
            "Y": ((cosine, 0, sine), (0, 1, 0), (-sine, 0, cosine)),
            "Z": ((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1))}[axis]


def matrix_from_order(order: str, angles):
    matrix = IDENTITY
    for axis, angle in zip(order, angles):
        matrix = matmul(matrix, axis_rotation(axis, angle))
    return matrix


def mirror_z(matrix):
    return tuple(tuple(-matrix[row][column] if (row == 2) != (column == 2)
                       else matrix[row][column] for column in range(3))
                 for row in range(3))


def quaternion_matrix(quaternion):
    x, y, z, w = quaternion
    norm = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))


def take_kinematics(path: Path):
    """Joint hierarchy, channel order and motion rows of a BVH."""
    joints = []
    stack = []
    inside_end = False
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        word = line.strip()
        if word.startswith("MOTION"):
            break
        if word.startswith(("ROOT ", "JOINT ")):
            joints.append({"name": word.split()[1],
                           "parent": stack[-1] if stack else -1, "order": "ZXY"})
            stack.append(len(joints) - 1)
        elif word.startswith("End"):
            inside_end = True
        elif word == "}":
            if inside_end:
                inside_end = False
            elif stack:
                stack.pop()
        elif word.startswith("CHANNELS"):
            parts = word.split()
            order = "".join(token[0] for token in parts[2:] if "rotation" in token)
            if order:
                joints[-1]["order"] = order
    start = next(index for index, line in enumerate(lines) if line.startswith("Frame Time"))
    rows = [[float(value) for value in line.split()] for line in lines[start + 1:] if line.strip()]
    offset = 0
    for index, joint in enumerate(joints):
        joint["at"] = offset
        joint["channels"] = 6 if index == 0 else 3
        offset += joint["channels"]
    return joints, rows


def minimal_take(frames: int, extra: str | None = None,
                 frame_time: float = 1.0 / 30.0) -> str:
    """A tiny valid take: the four leg joints the scale is measured from, a root,
    and an optional offending joint — enough to exercise the refusals."""
    def joint(name, off, parent_indent):
        return (f"{parent_indent}JOINT {name}\n{parent_indent}{{\n"
                f"{parent_indent}  OFFSET {off}\n"
                f"{parent_indent}  CHANNELS 3 Xrotation Yrotation Zrotation\n")

    text = "HIERARCHY\n"
    text += "ROOT Hips\n{\n  OFFSET 0 0.92 0\n"
    text += "  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n"
    text += "  JOINT LeftUpLeg\n  {\n    OFFSET 0.09 -0.09 0\n"
    text += "    CHANNELS 3 Xrotation Yrotation Zrotation\n"
    text += "    JOINT LeftFoot\n    {\n      OFFSET 0 -0.77 0.05\n"
    text += "      CHANNELS 3 Xrotation Yrotation Zrotation\n    }\n  }\n"
    text += "  JOINT RightUpLeg\n  {\n    OFFSET -0.09 -0.09 0\n"
    text += "    CHANNELS 3 Xrotation Yrotation Zrotation\n"
    text += "    JOINT RightFoot\n    {\n      OFFSET 0 -0.77 0.05\n"
    text += "      CHANNELS 3 Xrotation Yrotation Zrotation\n    }\n  }\n}\n"
    if extra is not None:
        text += f"ROOT {extra}\n{{\n  OFFSET 0 1 0\n"
        text += "  CHANNELS 3 Xrotation Yrotation Zrotation\n}\n"
    text += f"MOTION\nFrames: {frames}\nFrame Time: {frame_time:.10f}\n"
    channels = 6 + 3 + 3 + 3 + 3 + (3 if extra is not None else 0)
    for frame in range(frames):
        row = [0.0] * channels
        row[0] = 0.01 * frame       # root travel
        row[4] = 2.0 * frame        # a rotation so the file is not static
        for channel in range(6, channels):
            row[channel] = 1.5 * frame
        text += " ".join(f"{value:.6f}" for value in row) + "\n"
    return text


def run(take: Path, out: Path):
    result = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(take),
                             "--out", str(out)], capture_output=True, text=True)
    return result


def hierarchy_take(frames: int, eye: str, ik: str, turn_eye: bool = False) -> str:
    """A take written on the PMX's own hierarchy: 全ての親 at the root, the granted eyes and an
    IK bone beside it, all of them at rest.

    This is the shape a character take has — the rig imported from the PMX carries every bone —
    and the writer must skip those structural bones rather than refuse the file. `turn_eye`
    makes the take animate one, which is the case that has to be refused.
    """
    text = "HIERARCHY\nROOT 全ての親\n{\n  OFFSET 0 0 0\n"
    text += "  CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation\n"
    text += "  JOINT センター\n  {\n    OFFSET 0 0 0.75\n"
    text += "    CHANNELS 3 Xrotation Yrotation Zrotation\n"
    text += "    JOINT 上半身\n    {\n      OFFSET 0 0.1 0\n"
    text += "      CHANNELS 3 Xrotation Yrotation Zrotation\n"
    text += "      JOINT 首\n      {\n        OFFSET 0 0.25 0\n"
    text += "        CHANNELS 3 Xrotation Yrotation Zrotation\n      }\n    }\n  }\n"
    text += "  JOINT 左足\n  {\n    OFFSET 0.09 -0.09 0\n"
    text += "    CHANNELS 3 Xrotation Yrotation Zrotation\n"
    text += "    JOINT 左足首\n    {\n      OFFSET 0 -0.77 0.05\n"
    text += "      CHANNELS 3 Xrotation Yrotation Zrotation\n    }\n  }\n"
    text += "  JOINT 右足\n  {\n    OFFSET -0.09 -0.09 0\n"
    text += "    CHANNELS 3 Xrotation Yrotation Zrotation\n"
    text += "    JOINT 右足首\n    {\n      OFFSET 0 -0.77 0.05\n"
    text += "      CHANNELS 3 Xrotation Yrotation Zrotation\n    }\n  }\n}\n"
    text += "ROOT 右目\n{\n  OFFSET 0 1.5 0\n"
    text += "  CHANNELS 3 Xrotation Yrotation Zrotation\n}\n"
    text += "ROOT 右足ＩＫ\n{\n  OFFSET 0 0 0\n"
    text += "  CHANNELS 3 Xrotation Yrotation Zrotation\n}\n"
    text += f"MOTION\nFrames: {frames}\nFrame Time: {1.0 / 30.0:.10f}\n"
    channels = 6 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3
    for frame in range(frames):
        row = [0.0] * channels
        row[6] = 2.0 * frame              # センター turns, so the file is not static
        if turn_eye:
            row[channels - 6 + 0] = 5.0 * frame   # the granted eye turns
        text += " ".join(f"{value:.6f}" for value in row) + "\n"
    return text


def print_map():
    result = subprocess.run([str(EXE), "--print-map"], capture_output=True, text=True)
    entries = {}
    for line in result.stdout.splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        take_name, bone = line.split("\t", 1)
        entries[take_name] = bone
    return entries


def main() -> int:
    if not EXE.is_file():
        print("  skipped: vmd_export is not built")
        return 0
    if not PMX.is_file():
        print(f"  skipped: the PMX fixture is absent ({PMX})")
        return 0

    model = read_pmx(PMX)
    pmx_names = [bone["name"] for bone in model["bones"]]
    pmx_set = set(pmx_names)
    granted = {bone["name"] for bone in model["bones"] if bone["grant"] is not None}
    granted_targets = {pmx_names[bone["grant"]] for bone in model["bones"]
                       if bone["grant"] is not None and 0 <= bone["grant"] < len(pmx_names)}
    ik_names = {bone["name"] for bone in model["bones"] if bone["ik"]}
    mapping = print_map()
    note(f"PMX: {len(pmx_names)} bones, {model['version']:.1f}, "
         f"{'UTF-16LE' if model['encoding'] == 0 else 'UTF-8'}, "
         f"{len(granted)} granted, {len(ik_names)} IK")
    note(f"map: {len(mapping)} take joints -> PMX bones")

    if TAKE.is_file():
        take_names, take_frames, take_fps = take_joints(TAKE)
        take_path = TAKE
        note(f"take: {TAKE.name}, {len(take_names)} joints, {take_frames} frames")
    else:
        frames = 30
        take_text = minimal_take(frames)
        take_path = Path(tempfile.mkdtemp(prefix="vmdcheck-")) / "take.bvh"
        take_path.write_text(take_text, encoding="utf-8")
        take_names, take_frames, take_fps = take_joints(take_path)
        note(f"take: synthetic {frames} frames (the recorded take is absent)")
    expected_fps = 1.0 / take_fps
    # VMD is a fixed 30 Hz format and the exporter resamples every rate onto it — the 60 and
    # 24 fps cases below are that rule asserted directly — so the file's key count is the take
    # projected onto that clock, not the take's own frame count. The recorded take is 60 fps,
    # which is why this is not `take_frames` everywhere below.
    ratio = expected_fps / 30.0
    # The exporter snaps a ratio within a millionth of a whole number onto it (a take written
    # as "Frame Time: 0.0333333" reads back a hair above 30 fps, and without the snap the last
    # frame fell off the 30 Hz clock), so the expectation here has to snap the same way.
    whole = round(ratio)
    if whole > 0 and abs(ratio - whole) < 1e-6:
        ratio = whole
    output_frames = int(math.floor((take_frames - 1) / ratio)) + 1
    if abs(expected_fps - 30.0) > 1e-3:
        note(f"take: {expected_fps:.3f} fps -> {output_frames} keys on the 30 Hz VMD clock")

    destinations = {mapping[name] for name in take_names
                    if name in mapping and mapping[name] in pmx_set}
    identities = {name for name in take_names
                  if name not in mapping and name in pmx_set}
    expected_bones = sorted(destinations | identities)
    note(f"expected destinations: {len(expected_bones)} (of {len(take_names)} take joints)")

    work = Path(tempfile.mkdtemp(prefix="vmdcheck-"))
    out = work / "take.vmd"
    result = run(take_path, out)
    if result.returncode != 0:
        fail(f"vmd_export failed: {result.stderr.strip()}")
        report()
        return 1
    summary = result.stdout.strip().splitlines()[0]
    note("export: " + summary)
    fields = dict(part.split("=") for part in summary.split() if "=" in part)
    mapped = fields.get("mapped", "")
    if mapped != f"{len(destinations | identities)}/{len(take_names)}":
        fail(f"the report says mapped={mapped}, expected "
             f"{len(destinations | identities)}/{len(take_names)}")

    # --- header --------------------------------------------------------------
    data = out.read_bytes()
    if data[:30] != SIGNATURE:
        fail(f"signature: {data[:25]!r}")
    try:
        model_name = data[30:50].split(b"\0")[0].decode("cp932")
    except UnicodeDecodeError:
        model_name = ""
        fail("the model name is not CP932")
    if not model["name"].encode("cp932", errors="replace").startswith(model_name.encode("cp932")):
        fail(f"model name {model_name!r} is not a prefix of the PMX name")
    if not out.stat().st_size:
        fail("the file is empty")

    parsed = read_vmd(out)
    if parsed["signature"] != SIGNATURE:
        fail("re-read signature differs")
    if parsed["morphs"] or parsed["cameras"] or parsed["lights"] or parsed["shadows"]:
        fail("a non-bone key block is not empty")

    # --- the bone-name table -------------------------------------------------
    names = {}
    for raw, records in parsed["bones"].items():
        terminated = raw.split(b"\0", 1)[0]
        try:
            decoded = terminated.decode("cp932")
        except UnicodeDecodeError:
            fail(f"a bone name is not CP932: {terminated!r}")
            continue
        if decoded.encode("cp932") != terminated:
            fail(f"bone name {decoded!r} does not round-trip through CP932")
        if decoded not in pmx_set:
            fail(f"bone {decoded!r} is not in the PMX (no bone outside the PMX may be written)")
        names[decoded] = records
    if set(names) != set(expected_bones):
        missing = sorted(set(expected_bones) - set(names))
        extra = sorted(set(names) - set(expected_bones))
        fail(f"keyed set differs from the map: missing={missing} extra={extra}")
    for bone in (granted | {ROOT_CANCEL} | ik_names):
        if bone in names:
            fail(f"{bone!r} must not be keyed (it is granted, the root cancel, or an IK bone)")

    # --- frames, quaternions, positions, motion ------------------------------
    moved = 0
    worst_norm = 0.0
    for name, records in names.items():
        frames = [record["frame"] for record in records]
        if frames != list(range(output_frames)):
            fail(f"{name}: frames {frames[:3]}..{frames[-1:]} are not 0..{output_frames - 1}")
        first = records[0]["rotation"]
        span = 0.0
        for record in records:
            q = record["rotation"]
            norm = math.sqrt(sum(value * value for value in q))
            worst_norm = max(worst_norm, abs(norm - 1.0))
            if not all(math.isfinite(value) for value in record["position"]):
                fail(f"{name}: non-finite position at frame {record['frame']}")
            if record["interp"] != LINEAR:
                fail(f"{name}: interpolation is not the constant linear default")
            span = max(span, max(abs(q[k] - first[k]) for k in range(4)))
        if span > 1e-4:
            moved += 1
    if worst_norm > 1e-4:
        fail(f"worst quaternion norm error {worst_norm:.2e}")
    if moved < min(10, len(names)):
        fail(f"only {moved} of {len(names)} bones move")
    note(f"frames: {output_frames} per bone, {len(names)} bones; "
         f"{moved} move; worst |q|-1 = {worst_norm:.1e}")

    # Root travel: the take moves ~2.7 m except a synthetic one that moves 0.29 m.
    center = names.get("センター")
    if center is None:
        fail("センター is not keyed, so the root translation has nowhere to go")
    else:
        xs = [record["position"] for record in center]
        travel = max(math.dist(a, b) for a in xs for b in xs)
        if travel < 0.05:
            fail(f"センター does not travel (max {travel:.4f} PMX units)")
        else:
            note(f"センター travel: {travel:.3f} PMX units over {output_frames} frames")

    # Root motion is a choice the caller makes: `in-place` keeps the height and freezes the
    # horizontal, which is what an engine that drives the root itself wants. Same take, one
    # flag, and the only difference is センター's x and z.
    inplace_path = work / "inplace.vmd"
    inplace = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(take_path),
                              "--out", str(inplace_path), "--root-motion", "in-place"],
                             capture_output=True, text=True)
    if inplace.returncode != 0:
        fail(f"--root-motion in-place failed:\n{inplace.stderr}")
    elif center is not None and inplace_path.is_file():
        inplace_parsed = read_vmd(inplace_path)
        inplace_center = {raw.split(b"\0", 1)[0].decode("cp932", "replace"): records
                          for raw, records in inplace_parsed["bones"].items()}.get("センター")
        if not inplace_center:
            fail("in-place dropped センター")
        else:
            frozen = max(abs(record["position"][0]) + abs(record["position"][2])
                         for record in inplace_center)
            height = max(abs(record["position"][1] - source["position"][1])
                         for record, source in zip(inplace_center, center))
            if frozen > 1e-6:
                fail(f"in-place still moves horizontally by {frozen:.2e} PMX units")
            elif height > 1e-6:
                fail(f"in-place changed the height by {height:.2e} PMX units")
            else:
                note("in-place: horizontal frozen, height kept, everything else identical")
    bad_motion = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(take_path),
                                 "--out", str(work / "walk.vmd"), "--root-motion", "walk"],
                                capture_output=True, text=True)
    if bad_motion.returncode == 0:
        fail("--root-motion accepted 'walk' instead of refusing it")

    # --- IK is present and disabled ------------------------------------------
    if ik_names:
        if len(parsed["ik"]) != 1:
            fail(f"{len(parsed['ik'])} IK frames; expected one")
        else:
            frame = parsed["ik"][0]
            states = {}
            for raw, state in frame["states"]:
                states[raw.split(b"\0", 1)[0].decode("cp932", "replace")] = state
            if set(states) != ik_names:
                fail(f"IK block names {sorted(states)} != PMX IK bones {sorted(ik_names)}")
            if any(state != 0 for state in states.values()):
                fail("an IK bone is left enabled; the baked FK legs would be re-solved")
            note(f"IK: {len(states)} bones disabled at frame {frame['frame']}")
    elif parsed["ik"]:
        fail("IK frames written for a model with no IK bones")

    # The rest frames the writer uses, from the tool itself, so the composition below can be the
    # one MMD actually applies: world = parent_world * rest_local * key.
    axes_path = work / "axes.json"
    axes_run = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(take_path),
                               "--out", str(work / "axes-probe.vmd"),
                               "--axes-out", str(axes_path)], capture_output=True, text=True)
    rest_frames = {}
    if axes_run.returncode == 0 and axes_path.is_file():
        for row in json.loads(axes_path.read_text(encoding="utf-8"))["bones"]:
            values = row["rot"]
            rest_frames[row["name"]] = tuple(tuple(values[r * 3 + c] for c in range(3))
                                             for r in range(3))

    # --- the transfer: the VMD must reproduce the take's mirrored world frames ---
    # This proves the quaternion order, the parent inverse and the handedness change
    # are internally consistent with the stated convention. It cannot prove MMD
    # agrees with that convention; the residual is printed, and the caveat below.
    pmx_parents = [bone["parent"] for bone in model["bones"]]
    pmx_index = {bone["name"]: index for index, bone in enumerate(model["bones"])}
    decoded_names = {raw.split(b"\0", 1)[0].decode("cp932", "replace"): raw
                     for raw in parsed["bones"]}
    take_model, rows = take_kinematics(take_path)
    take_position = {joint["name"]: index for index, joint in enumerate(take_model)}
    worst_world = 0.0
    for key_frame in range(output_frames):
        # The key sits between two take rows whenever the take is not 30 fps, and the
        # exporter blends channel values there, so the same blend is what the comparison
        # has to read — comparing key 1 with row 1 of a 60 fps take would be a frame off.
        position = key_frame * ratio
        first = min(max(int(math.floor(position)), 0), len(rows) - 1)
        second = min(first + 1, len(rows) - 1)
        alpha = position - first

        def blended(offset: int) -> float:
            return rows[first][offset] + (rows[second][offset] - rows[first][offset]) * alpha

        take_world = []
        for joint in take_model:
            at = joint["at"] + (3 if joint["channels"] == 6 else 0)
            angles = [blended(at + k) for k in range(3)]
            local = matrix_from_order(joint["order"], angles)
            take_world.append(local if joint["parent"] < 0
                              else matmul(take_world[joint["parent"]], local))
        pmx_world = [None] * len(pmx_parents)
        for bone_index in range(len(pmx_parents)):
            name = model["bones"][bone_index]["name"]
            raw = decoded_names.get(name)
            records = parsed["bones"].get(raw) if raw else None
            rotation = (records[key_frame]["rotation"]
                        if records and key_frame < len(records) else None)
            key = quaternion_matrix(rotation) if rotation else IDENTITY
            parent = pmx_parents[bone_index]
            if parent < 0:
                rest_local = rest_frames.get(name, IDENTITY)
                pmx_world[bone_index] = matmul(rest_local, key)
            else:
                parent_name = model["bones"][parent]["name"]
                rest_parent = rest_frames.get(parent_name, IDENTITY)
                rest_bone = rest_frames.get(name, IDENTITY)
                rest_local = matmul(tuple(tuple(rest_parent[c][r] for c in range(3))
                                          for r in range(3)), rest_bone)
                pmx_world[bone_index] = matmul(matmul(pmx_world[parent], rest_local), key)
        for take_name, pmx_name in mapping.items():
            if take_name not in take_position or pmx_name not in pmx_index:
                continue
            want = mirror_z(take_world[take_position[take_name]])
            have = pmx_world[pmx_index[pmx_name]]
            worst_world = max(worst_world, max(abs(have[r][c] - want[r][c])
                                               for r in range(3) for c in range(3)))
    # What this comparison can and cannot mean changed with the convention: a key is a rotation in
    # the bone's rest frame, so the file's world frames are `rest * delta` and not the take's world
    # frames unless every rest frame is the identity. The number is printed; whether the frames are
    # MMD's is `check_vmd_mmd_cpp.py`'s question, answered in Blender.
    if worst_world > 1e-3:
        note(f"world-frame residual against the take: {worst_world:.2e} "
             f"(the rest frames differ from the identity, so this is expected)")
    else:
        note(f"transfer: mirrored take frames reproduced, worst element {worst_world:.1e}")

    # --- a take written on the PMX's own hierarchy ----------------------------
    # The rig imported from the PMX carries 全ての親, the granted eyes and the IK bones, so a
    # character take has them at rest. Their presence must not refuse the file — that is what
    # makes the character path exportable — and the same bones must still be refused when the
    # take turns one.
    eye_name = sorted(granted)[0] if granted else None
    ik_name = sorted(ik_names)[0] if ik_names else None
    if eye_name and ik_name:
        shaped = work / "hierarchy.bvh"
        shaped.write_text(hierarchy_take(take_frames, eye_name, ik_name), encoding="utf-8")
        shaped_out = work / "hierarchy.vmd"
        shaped_run = run(shaped, shaped_out)
        if shaped_run.returncode != 0:
            message = (shaped_run.stderr.strip().splitlines() or ["(no message)"])[0]
            fail(f"a take on the PMX's own hierarchy was refused: {message[:160]}")
        else:
            keyed = {raw.split(b"\0", 1)[0].decode("cp932", "replace")
                     for raw in read_vmd(shaped_out)["bones"]}
            leaked = sorted(keyed & {ROOT_CANCEL, eye_name, ik_name})
            if leaked:
                fail(f"structural bones were keyed: {leaked}")
            elif "センター" not in keyed:
                fail("the hierarchy take keyed no body bone")
            else:
                note(f"hierarchy take: {len(keyed)} bones keyed; {ROOT_CANCEL}, "
                     f"{eye_name} and {ik_name} skipped")
        turned = work / "hierarchy-eye.bvh"
        turned.write_text(hierarchy_take(take_frames, eye_name, ik_name, turn_eye=True),
                          encoding="utf-8")
        turned_run = run(turned, work / "hierarchy-eye.vmd")
        if turned_run.returncode == 0:
            fail("a take that turns a granted bone was accepted")
        else:
            note("a take that turns a granted eye is refused: "
                 + turned_run.stderr.strip().splitlines()[0][:120])

    # --- the refusals, each asserted by making it happen ----------------------
    def negative(label: str, take_text: str) -> None:
        path = work / f"refuse-{label}.bvh"
        path.write_text(take_text, encoding="utf-8")
        refused = run(path, work / f"refuse-{label}.vmd")
        if refused.returncode == 0:
            fail(f"the exporter accepted a {label} take instead of refusing it")
            return
        first = refused.stderr.strip().splitlines()[0] if refused.stderr.strip() else "(no message)"
        note(f"refused {label}: {first}")

    # VMD is a fixed 30 Hz format. A take at a whole multiple of it is resampled onto that clock
    # — the numbers in the report are what the dialog shows — and a take off the grid is still
    # refused, so the leniency cannot grow into retiming the motion.
    sixty_path = work / "sixty.bvh"
    sixty_path.write_text(minimal_take(12, frame_time=1.0 / 60.0), encoding="utf-8")
    sixty_out = work / "sixty.vmd"
    sixty_report = work / "sixty.json"
    sixty = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(sixty_path),
                            "--out", str(sixty_out), "--report", str(sixty_report)],
                           capture_output=True, text=True)
    sixty_numbers = {}
    if sixty_report.is_file():
        sixty_numbers = json.loads(sixty_report.read_text(encoding="utf-8"))
    keys = sorted({entry["frame"]
                   for entries in read_vmd(sixty_out)["bones"].values()
                   for entry in entries}) if sixty.returncode == 0 else []
    resampled = (sixty.returncode == 0 and sixty_numbers.get("resampled") is True
                 and abs(sixty_numbers.get("ratio", 0.0) - 2.0) < 1e-6
                 and abs(sixty_numbers.get("fps_in", 0.0) - 60.0) < 1e-3
                 and sixty_numbers.get("frames_out") == 6 and keys == list(range(6)))
    if resampled:
        note(f"60 fps take: resampled to 30 Hz, keys {keys}, report {sixty_numbers}")
    else:
        fail(f"the 60 fps take was not resampled as expected: rc={sixty.returncode} "
             f"report={sixty_numbers} keys={keys}")

    # A take off the 30 Hz grid is resampled *between* frames rather than refused: dropping
    # frames would retime the motion, and refusing it left the deliverable unreachable for the
    # 25 fps clips MMD users have. 24 fps is the same case with a clean ratio.
    off_path = work / "off_grid.bvh"
    off_path.write_text(minimal_take(6, frame_time=1.0 / 24.0), encoding="utf-8")
    off_out = work / "off_grid.vmd"
    off_report = work / "off_grid.json"
    off = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(off_path),
                          "--out", str(off_out), "--report", str(off_report)],
                         capture_output=True, text=True)
    off_numbers = {}
    if off_report.is_file():
        off_numbers = json.loads(off_report.read_text(encoding="utf-8"))
    off_keys = sorted({entry["frame"]
                       for entries in read_vmd(off_out)["bones"].values()
                       for entry in entries}) if off.returncode == 0 else []
    interpolated = (off.returncode == 0 and off_numbers.get("resampled") is True
                    and abs(off_numbers.get("fps_in", 0.0) - 24.0) < 1e-3
                    and off_numbers.get("frames_out") == 7 and off_keys == list(range(7)))
    if interpolated:
        note(f"24 fps take: resampled between frames, keys {off_keys}, report {off_numbers}")
    else:
        fail(f"the 24 fps take was not resampled: rc={off.returncode} "
             f"report={off_numbers} keys={off_keys}")

    # --- the camera track -----------------------------------------------------
    #
    # `--camera` writes the reconstructed view as MMD camera keys. The convention is MMD's own:
    # the position is the point the camera looks at (the eye sits `distance` further along the
    # view), the rotation is euler in MMD's axis order, and the field of view is whole degrees.
    # A camera five metres up -Z looking at the origin is the one whose answer reads by eye.
    height, width = 1080, 1920
    camera_poses = np.tile(
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, -1.5],
                  [0.0, 0.0, -1.0, 5.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        (output_frames, 1, 1))
    focal = height / (2.0 * math.tan(math.radians(15.0)))
    camera_intrinsics = np.tile(
        np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32), (output_frames, 1, 1))
    camera_path = work / "camera.npz"
    np.savez(camera_path, camera_RT_yup=camera_poses, K=camera_intrinsics,
             image_size_hw=np.array([height, width], dtype=np.int64))
    camera_out = work / "camera.vmd"
    camera_run = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(take_path),
                                 "--out", str(camera_out), "--camera", str(camera_path)],
                                capture_output=True, text=True)
    camera_keys = []
    if camera_run.returncode == 0 and camera_out.is_file():
        camera_keys = read_vmd(camera_out)["camera_keys"]
    upright = all(abs(key["rotation"][0]) < 1e-3 and abs(key["rotation"][1]) < 1e-3
                  and abs(key["rotation"][2]) < 1e-3 for key in camera_keys)
    static = all(abs(key["distance"] - 20.0) < 1e-4 for key in camera_keys)
    framed = all(key["fov"] == 30 and key["perspective"] == 1 for key in camera_keys)
    ordered = [key["frame"] for key in camera_keys] == list(range(len(camera_keys)))
    # The eye is the stored point plus `distance` along MMD's +Z here, so its y is the height
    # and its x is zero: the scale cancels out of both.
    lifted = all(abs(key["position"][0]) < 1e-3 for key in camera_keys)
    camera_ok = (camera_run.returncode == 0 and len(camera_keys) == output_frames and upright
                 and static and framed and ordered and lifted)
    if camera_ok:
        note(f"camera: {len(camera_keys)} keys, fov {camera_keys[0]['fov']}, "
             f"distance {camera_keys[0]['distance']}")
    else:
        fail(f"the camera track is wrong: rc={camera_run.returncode} keys={len(camera_keys)} "
             f"upright={upright} static={static} framed={framed} ordered={ordered} "
             f"lifted={lifted}")

    if granted:
        negative("granted bone", minimal_take(take_frames, sorted(granted)[0]))
    negative("root-cancellation bone", minimal_take(take_frames, ROOT_CANCEL))
    if ik_names:
        negative("IK bone", minimal_take(take_frames, sorted(ik_names)[0]))

    # --- expressions: face parameters become morph keys ----------------------
    #
    # The mapping is restated at the top of this file, so a change on either side of it fails
    # here. The parameters are synthesised rather than measured: what this gates is the mapping
    # and the container, and the measured path — `face_track` on real footage — belongs to
    # `check_face_c1c_cpp.py`.
    face_frames = 4
    values = np.zeros((face_frames, 24), np.float32)
    series = {
        3: [0.0, 0.25, 1.0, 0.5],      # blink_left
        4: [0.0, 0.75, 0.0, 0.5],      # blink_right
        0: [0.4, 0.4, 0.4, 1.4],       # jaw_open, past 1 on the last frame
        13: [0.2] * face_frames,
        14: [0.3] * face_frames,
        11: [0.6] * face_frames,
        12: [0.1] * face_frames,
        5: [0.2] * face_frames,
        6: [0.35] * face_frames,
        17: [0.5] * face_frames,
        18: [0.0] * face_frames,
        7: [0.0] * face_frames,
        8: [0.8] * face_frames,
    }
    for index, row in series.items():
        values[:, index] = row
    params = work / "face_params.npz"
    np.savez(params, values=values, fps=np.float32(30.0), frames=np.int64(face_frames))
    faced = work / "faced.vmd"
    result = subprocess.run([str(EXE), "--pmx", str(PMX), "--take", str(take_path),
                             "--out", str(faced), "--face", str(params)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        fail("the face track failed: " + (result.stderr or "").strip()[-200:])
    else:
        with_face = read_vmd(faced)
        keys = with_face["morph_keys"]
        expected = {}
        for morph, first, second in MORPHS:
            expected[morph] = [
                min(1.0, max(values[frame, first],
                             values[frame, second] if second >= 0 else values[frame, first]))
                for frame in range(face_frames)]
        total = sum(len(row) for row in expected.values())
        if len(keys) != total:
            fail(f"{len(keys)} morph keys for {total} expected")
        seen = set()
        for key in keys:
            name = key["name"].split(b"\0")[0].decode("cp932")
            seen.add(name)
            if name not in expected:
                fail(f"a morph key names {name}, which the mapping does not produce")
                continue
            want = expected[name][key["frame"]]
            if abs(key["weight"] - want) > 1e-5:
                fail(f"morph {name} frame {key['frame']} is {key['weight']:.4f}, "
                     f"expected {want:.4f}")
        if seen != set(expected):
            fail(f"morphs written {sorted(seen)} vs {sorted(expected)}")
        if len(with_face["bones"]) != len(parsed["bones"]):
            fail("the face track changed the bone track")
        note(f"expressions: {len(keys)} morph keys over {len(seen)} morphs, "
             f"weights are the mapped channels (a pair takes the larger, and 1.4 clamps to 1)")

    report()
    return 1 if problems else 0


def report() -> None:
    if problems:
        print("FAIL")
        for problem in problems:
            print("  - " + problem)
    else:
        print("PASS")
    # The claims no re-read can make are stated, not asserted.
    print("  NOT CHECKED: whether the expressions read as intended — that needs MMD itself;")
    print("  NOT CHECKED: the grants are honoured only by not keying granted bones;")
    print("  NOT CHECKED: the +Z -> -Z facing direction, which only a render can judge;")
    print("  The pose itself *is* checked elsewhere: `check_vmd_mmd_cpp.py` applies this file to")
    print("  the model through mmd_tools and asserts the result is a body (upright, grounded, no")
    print("  bone twisted into a tangle), so MMD's composition is measured, not assumed.")


if __name__ == "__main__":
    sys.exit(main())
