"""Diff the native binary FBX writer against `mocap.fbx_writer`.

Both writers get the same take: a 52-bone rig fitted from a plain rest pose, its
display/rest frames, the leaf tips and a short random motion. The two files are
then parsed back and compared node by node, so this checks the record layout, the
property encodings, the bind table and the curve values - not just that a file
appeared.

usage: check.cmd check_fbx_cpp.py
"""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "fbx_probe.exe"
MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
ARRAY_TYPES = {
    "f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "?",
}

# A plain humanoid rest pose in the reference's 22-joint order: enough for the
# fitter to produce a complete 52-bone export skeleton without a body model.
REST = np.array([
    [0.00, 0.95, 0.00],    # Hips
    [0.09, 0.90, 0.00],    # LeftUpLeg
    [-0.09, 0.90, 0.00],   # RightUpLeg
    [0.00, 1.05, 0.01],    # Spine
    [0.09, 0.50, 0.00],    # LeftLeg
    [-0.09, 0.50, 0.00],   # RightLeg
    [0.00, 1.20, -0.14],   # Spine1
    [0.09, 0.08, 0.00],    # LeftFoot
    [-0.09, 0.08, 0.00],   # RightFoot
    [0.00, 1.35, -0.29],   # Spine2
    [0.09, 0.02, 0.12],    # LeftToeBase
    [-0.09, 0.02, 0.12],   # RightToeBase
    [0.00, 1.47, -0.41],   # Neck
    [0.04, 1.50, -0.42],   # LeftShoulder
    [-0.04, 1.50, -0.42],  # RightShoulder
    [0.00, 1.65, -0.41],   # Head
    [0.19, 1.50, -0.42],   # LeftArm
    [-0.19, 1.50, -0.42],  # RightArm
    [0.44, 1.50, -0.42],   # LeftForeArm
    [-0.44, 1.50, -0.42],  # RightForeArm
    [0.70, 1.50, -0.42],   # LeftHand
    [-0.70, 1.50, -0.42],  # RightHand
])


# --- binary FBX reader ------------------------------------------------------
def parse_props(data: bytes, offset: int, length: int):
    end = offset + length
    values = []
    while offset < end:
        code = chr(data[offset])
        offset += 1
        if code == "Y":
            values.append(struct.unpack_from("<h", data, offset)[0])
            offset += 2
        elif code == "C":
            values.append(bool(data[offset]))
            offset += 1
        elif code == "I":
            values.append(struct.unpack_from("<i", data, offset)[0])
            offset += 4
        elif code == "F":
            values.append(struct.unpack_from("<f", data, offset)[0])
            offset += 4
        elif code == "D":
            values.append(struct.unpack_from("<d", data, offset)[0])
            offset += 8
        elif code == "L":
            values.append(struct.unpack_from("<q", data, offset)[0])
            offset += 8
        elif code == "S":
            size = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            values.append(data[offset:offset + size].decode("utf-8"))
            offset += size
        elif code in ARRAY_TYPES:
            count, _, packed = struct.unpack_from("<III", data, offset)
            offset += 12
            raw = zlib.decompress(data[offset:offset + packed]) if packed else b""
            offset += packed
            values.append(np.frombuffer(raw, dtype=ARRAY_TYPES[code], count=count).copy())
        else:
            raise SystemExit(f"unknown FBX property code {code!r}")
    return values


def parse_nodes(data: bytes, offset: int, limit: int):
    nodes = []
    while offset + 13 <= limit:
        end, count, prop_len, name_len = struct.unpack_from("<IIIB", data, offset)
        if end == 0:
            return nodes, offset + 13
        if count < 0 or end > limit or end <= offset:
            raise SystemExit(f"corrupt FBX record at {offset}")
        name = data[offset + 13:offset + 13 + name_len].decode("ascii")
        start = offset + 13 + name_len
        props = parse_props(data, start, prop_len)
        children, _ = parse_nodes(data, start + prop_len, end - 13)
        nodes.append((name, props, children))
        offset = end
    return nodes, offset


def parse(path: Path):
    data = path.read_bytes()
    if data[:23] != MAGIC:
        raise SystemExit(f"{path.name}: not a binary FBX")
    version = struct.unpack_from("<I", data, 23)[0]
    nodes, offset = parse_nodes(data, 27, len(data))
    if data[offset - 13:offset] != b"\0" * 13:
        raise SystemExit(f"{path.name}: missing the top-level terminator")
    return version, nodes, data


# --- comparison -------------------------------------------------------------
def compare_values(left, right, where, problems):
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        a = np.asarray(left)
        b = np.asarray(right)
        if a.shape != b.shape or a.dtype != b.dtype:
            problems.append(f"{where}: array {a.shape}{a.dtype} vs {b.shape}{b.dtype}")
            return
        if a.size and not np.allclose(a, b, rtol=1e-9, atol=1e-9):
            problems.append(f"{where}: array differs, max|d|={np.abs(a - b).max():.3e}")
        return
    if isinstance(left, float) or isinstance(right, float):
        if not np.isclose(float(left), float(right), rtol=1e-9, atol=1e-12):
            problems.append(f"{where}: {left!r} vs {right!r}")
        return
    if left != right:
        problems.append(f"{where}: {left!r} vs {right!r}")


def compare_nodes(left, right, where, problems):
    if len(left) != len(right):
        problems.append(f"{where}: {len(left)} records vs {len(right)}")
        return
    for index, (first, second) in enumerate(zip(left, right)):
        name_a, props_a, children_a = first
        name_b, props_b, children_b = second
        spot = f"{where}/{name_a}[{index}]"
        if name_a != name_b:
            problems.append(f"{spot}: named {name_a} vs {name_b}")
            continue
        if len(props_a) != len(props_b):
            problems.append(f"{spot}: {len(props_a)} properties vs {len(props_b)}")
            continue
        for position, (value_a, value_b) in enumerate(zip(props_a, props_b)):
            compare_values(value_a, value_b, f"{spot}#{position}", problems)
        compare_nodes(children_a, children_b, spot, problems)


# --- the take ---------------------------------------------------------------
def build_take(frames: int, seed: int):
    from mocap.bone_overlay import reference_frame
    from mocap.bvh_bind import bind_pose
    from mocap.mixamo_rig import skeleton

    rig = skeleton(REST)
    binding = bind_pose(rig)
    names = [name.rsplit(":", 1)[-1] for name in rig["names"]]
    parents = np.asarray(rig["parents"], dtype=np.int64)
    rest = np.asarray(binding["rest"], float)
    ends = np.asarray(binding["ends"], float)

    display = np.tile(np.eye(3), (52, 1, 1))
    for joint, parent in enumerate(parents):
        children = np.flatnonzero(parents == joint)
        delta = rest[children].mean(0) - rest[joint] if len(children) else ends[joint]
        if np.linalg.norm(delta) < 1e-3:
            delta = delta + np.array([0.0, 0.1, 0.0])
        display[joint] = reference_frame(delta)
    tip = np.einsum("nji,nj->ni", display, ends)

    # A small random motion, forward-kinematic in the stored bone frames: each
    # child sits at its parent's rest offset rotated by the parent's own frame,
    # which is the rigidity the writer verifies.
    rng = np.random.default_rng(seed)
    angles = np.zeros((frames, 52, 3))
    angles[:, :22] = rng.normal(scale=0.12, size=(frames, 22, 3))
    angles[:, 22:] = angles[:, parents[22:]]
    global_frames = np.zeros((frames, 52, 4, 4))
    for index in range(frames):
        world = np.zeros((52, 3, 3))
        positions = np.zeros((52, 3))
        for joint, parent in enumerate(parents):
            local = _rotvec(angles[index, joint])
            if parent < 0:
                world[joint] = local
                positions[joint] = rest[joint] + [0.02 * index / max(1, frames), 0.0, 0.0]
            else:
                world[joint] = world[parent] @ local
                parent_frame = global_frames[index, parent, :3, :3]
                positions[joint] = positions[parent] + parent_frame @ (rest[joint] - rest[parent])
            global_frames[index, joint, :3, :3] = world[joint] @ display[joint].T
            global_frames[index, joint, :3, 3] = positions[joint]
            global_frames[index, joint, 3, 3] = 1.0
    return dict(names=names, parents=parents, rest=rest, rest_frames=display, display=display,
                tip=tip, frames=global_frames, fps=30.0)


def _rotvec(vector):
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = np.asarray(vector, float) / angle
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def run_case(take, label: str, tpose: bool, reference_write):
    work = Path(tempfile.mkdtemp(prefix="fbx_cpp_"))
    expected = work / "reference.fbx"
    actual = work / "native.fbx"
    arguments = dict(names=take["names"], parents=take["parents"], rest=take["rest"],
                     rest_frames=take["rest_frames"], display=take["display"],
                     tip_local=take["tip"], frames=take["frames"], fps=take["fps"],
                     rig_name="SourceAnimation", prepend_tpose=tpose)
    reference_write(expected, **arguments)

    archive = work / "take.npz"
    np.savez(archive, parents=take["parents"], rest=take["rest"],
             rest_frames=take["rest_frames"], display=take["display"], tip=take["tip"],
             frames=take["frames"], fps=np.array(take["fps"]),
             names=np.array(take["names"]))
    command = [str(EXE), str(archive), str(actual)]
    if tpose:
        command.append("--tpose")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{label}: fbx_probe failed: {result.stderr}")
    print("  " + result.stdout.strip())

    version_a, nodes_a, bytes_a = parse(expected)
    version_b, nodes_b, bytes_b = parse(actual)
    problems = []
    if version_a != version_b:
        problems.append(f"version {version_a} vs {version_b}")
    compare_nodes(nodes_a, nodes_b, "", problems)
    size_ok = len(bytes_b) >= len(bytes_a)
    print(f"  {label}: reference={len(bytes_a)} B native={len(bytes_b)} B "
          f"nodes={len(nodes_a)} differences={len(problems)}")
    for problem in problems[:8]:
        print("    " + problem)
    return size_ok and not problems


def main() -> int:
    if not EXE.is_file():
        print("  skipped: fbx_probe is not built")
        return 0
    try:
        from mocap.fbx_writer import write as reference_write
    except ImportError as problem:
        print(f"  skipped: the reference writer is unavailable ({problem.name})")
        return 0
    take = build_take(frames=9, seed=11)
    print(f"  rig: {len(take['names'])} bones, frames={take['frames'].shape[0]}, "
          f"tips=({take['tip'].min():.3f}..{take['tip'].max():.3f})")
    ok = []
    ok.append(run_case(take, "plain take", False, reference_write))
    ok.append(run_case(take, "with T-pose frame", True, reference_write))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
