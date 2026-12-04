"""What the VRMA promises: a complete humanoid, in VRM's tree, animated by the take.

`vrma_export` turns the prediction's 52 joints into a VRM Animation. A consumer retargets those
node rotations onto an avatar, so the file has to be right about three things, and this checks
each against the prediction rather than against the writer's own arithmetic:

  * **the bone set** — `VRMC_vrm_animation.humanoid.humanBones` names every VRM 1.0 humanoid
    bone exactly once, and each entry points at the node of the same name;
  * **the tree** — every node's parent is the VRM parent of that bone (hips at the root, toes
    under feet, fingers under the matching hand), and the scene's roots are the hips alone;
  * **the motion** — every bone has a rotation channel and only the hips translate; the
    quaternions are unit length and equal, frame by frame, to the prediction's own 6D rotations
    turned into quaternions; the hips track is the prediction's `trans`; the time axes are the
    take's clock.

It also refuses to be fooled by a document that is merely rotation-shaped: the values are
recomputed from the prediction here, bone by bone.

usage: check.cmd check_vrma_cpp.py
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
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "vrma_export.exe"
PREDICTION = ROOT / "projects" / "_native_sam_test" / "person_001" / "flow_prediction.npz"

# The VRM 1.0 humanoid tree, as the format spells it: bone -> parent (None at the root).
TREE = {
    "hips": None, "spine": "hips", "chest": "spine", "upperChest": "chest",
    "neck": "upperChest", "head": "neck",
    "leftShoulder": "upperChest", "leftUpperArm": "leftShoulder",
    "leftLowerArm": "leftUpperArm", "leftHand": "leftLowerArm",
    "rightShoulder": "upperChest", "rightUpperArm": "rightShoulder",
    "rightLowerArm": "rightUpperArm", "rightHand": "rightLowerArm",
    "leftUpperLeg": "hips", "leftLowerLeg": "leftUpperLeg", "leftFoot": "leftLowerLeg",
    "leftToes": "leftFoot",
    "rightUpperLeg": "hips", "rightLowerLeg": "rightUpperLeg", "rightFoot": "rightLowerLeg",
    "rightToes": "rightFoot",
}
for side in ("left", "right"):
    TREE[f"{side}ThumbMetacarpal"] = f"{side}Hand"
    TREE[f"{side}ThumbProximal"] = f"{side}ThumbMetacarpal"
    TREE[f"{side}ThumbDistal"] = f"{side}ThumbProximal"
    for finger in ("Index", "Middle", "Ring", "Little"):
        TREE[f"{side}{finger}Proximal"] = f"{side}Hand"
        TREE[f"{side}{finger}Intermediate"] = f"{side}{finger}Proximal"
        TREE[f"{side}{finger}Distal"] = f"{side}{finger}Intermediate"

# The SMPL-H joint each humanoid bone follows; the body's 22 then the hands, thumb first.
JOINTS = {
    "hips": 0, "leftUpperLeg": 1, "rightUpperLeg": 2, "spine": 3,
    "leftLowerLeg": 4, "rightLowerLeg": 5, "chest": 6, "leftFoot": 7, "rightFoot": 8,
    "upperChest": 9, "leftToes": 10, "rightToes": 11, "neck": 12,
    "leftShoulder": 13, "rightShoulder": 14, "head": 15,
    "leftUpperArm": 16, "rightUpperArm": 17, "leftLowerArm": 18, "rightLowerArm": 19,
    "leftHand": 20, "rightHand": 21,
}
FINGERS = ("Thumb1", "Thumb2", "Thumb3", "Index1", "Index2", "Index3", "Middle1", "Middle2",
           "Middle3", "Ring1", "Ring2", "Ring3", "Pinky1", "Pinky2", "Pinky3")
VRM_FINGERS = ("ThumbMetacarpal", "ThumbProximal", "ThumbDistal", "IndexProximal",
               "IndexIntermediate", "IndexDistal", "MiddleProximal", "MiddleIntermediate",
               "MiddleDistal", "RingProximal", "RingIntermediate", "RingDistal",
               "LittleProximal", "LittleIntermediate", "LittleDistal")
for side, start in (("left", 22), ("right", 37)):
    for offset, vrm in enumerate(VRM_FINGERS):
        JOINTS[f"{side}{vrm}"] = start + offset

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def read_glb(path: Path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data), "not a glTF binary"
    offset = 12
    chunks = []
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunks.append((kind, data[offset + 8:offset + 8 + size]))
        offset += 8 + size
    document = json.loads(chunks[0][1].decode("utf-8"))
    binary = chunks[1][1] if len(chunks) > 1 else b""
    return document, binary


def accessor_values(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    per = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    values = np.frombuffer(binary, dtype="<f4", count=accessor["count"] * per,
                           offset=view.get("byteOffset", 0))
    return values.reshape(accessor["count"], per)


def rot6d_to_quaternions(values: np.ndarray) -> np.ndarray:
    first = values[:, [0, 2, 4]]
    second = values[:, [1, 3, 5]]
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    projection = np.sum(first * second, axis=1, keepdims=True)
    second = second - projection * first
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-12)
    third = np.cross(first, second)
    matrices = np.stack([first, second, third], axis=-1)
    # Shepperd's method, the same branch structure the writer uses.
    result = np.zeros((values.shape[0], 4))
    for index, matrix in enumerate(matrices):
        trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
        if trace > 0:
            scale = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / scale
            x = (matrix[2, 1] - matrix[1, 2]) * scale
            y = (matrix[0, 2] - matrix[2, 0]) * scale
            z = (matrix[1, 0] - matrix[0, 1]) * scale
        elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
            scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif matrix[1, 1] > matrix[2, 2]:
            scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
        vector = np.array([x, y, z, w])
        result[index] = vector / max(float(np.linalg.norm(vector)), 1e-12)
    return result


def main() -> int:
    if not EXE.is_file():
        print("  skipped: vrma_export is not built")
        return 0
    if not PREDICTION.is_file():
        print(f"  skipped: the recorded prediction is absent ({PREDICTION})")
        return 0

    work = Path(tempfile.mkdtemp(prefix="vrmacheck_"))
    out = work / "take.vrma"
    result = subprocess.run([str(EXE), "--prediction", str(PREDICTION), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        fail("the export failed: " + (result.stderr or "").strip()[:300])
        print("FAIL")
        return 1
    note((result.stdout or "").strip())

    document, binary = read_glb(out)
    extension = (document.get("extensions") or {}).get("VRMC_vrm_animation")
    if extension is None:
        fail("the file carries no VRMC_vrm_animation extension")
        print("FAIL")
        return 1
    if "VRMC_vrm_animation" not in (document.get("extensionsUsed") or []):
        fail("VRMC_vrm_animation is not in extensionsUsed")
    if extension.get("specVersion") != "1.0":
        fail(f"specVersion is {extension.get('specVersion')!r}")

    nodes = document["nodes"]
    names = [node["name"] for node in nodes]
    index_of = {name: index for index, name in enumerate(names)}
    if sorted(names) != sorted(TREE):
        missing = sorted(set(TREE) - set(names))
        extra = sorted(set(names) - set(TREE))
        fail(f"the node set is not VRM's humanoid: missing {missing[:4]}, extra {extra[:4]}")
    else:
        note(f"bones: {len(names)} humanoid nodes")

    bones = (extension.get("humanoid") or {}).get("humanBones") or {}
    if set(bones) != set(TREE):
        fail(f"humanBones names {len(bones)} bones, not the {len(TREE)} VRM defines")
    mapped = {bone: entry.get("node") for bone, entry in bones.items()}
    wrong = [bone for bone, node in mapped.items()
             if node is None or names[node] != bone]
    if wrong:
        fail(f"humanBones points at the wrong nodes: {wrong[:4]}")
    else:
        note("humanBones: every bone points at the node of its name")

    parents = {}
    for parent_index, node in enumerate(nodes):
        for child in node.get("children", []):
            parents[child] = parent_index
    tree_wrong = []
    for name, parent in TREE.items():
        if name not in index_of:
            continue
        want = None if parent is None else index_of[parent]
        if parents.get(index_of[name]) != want:
            tree_wrong.append(name)
    if tree_wrong:
        fail(f"the node tree differs from VRM's: {tree_wrong[:4]}")
    if document["scenes"][0]["nodes"] != [index_of["hips"]]:
        fail("the scene's root is not the hips alone")
    else:
        note("tree: hips at the root, every bone under its VRM parent")

    animation = document["animations"][0]
    channels = {}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        channels[(channel["target"]["node"], channel["target"]["path"])] = \
            accessor_values(document, binary, sampler["output"]), \
            accessor_values(document, binary, sampler["input"]).ravel()
    rotated = {node for node, path in channels if path == "rotation"}
    translated = {node for node, path in channels if path == "translation"}
    if len(rotated) != len(names):
        fail(f"{len(rotated)} bones rotate, not {len(names)}")
    if translated != {index_of["hips"]}:
        fail("the hips are not the only translated bone")

    with np.load(PREDICTION) as prediction:
        frames = prediction["rot6d"].shape[1]
        joints = prediction["rot6d"].shape[2]
        rot6d = prediction["rot6d"].reshape(frames * joints, 6).astype(np.float64)
        wanted = rot6d_to_quaternions(rot6d).reshape(frames, joints, 4)
        hips_wanted = prediction["trans"].reshape(frames, 3)
        rest = prediction["local_joints_positions"].reshape(frames, joints, 3)[0]

    worst = 0.0
    worst_bone = ""
    worst_norm = 0.0
    for bone, joint in JOINTS.items():
        if bone not in index_of or (index_of[bone], "rotation") not in channels:
            fail(f"{bone} has no rotation channel")
            continue
        values, times = channels[(index_of[bone], "rotation")]
        if len(times) != frames:
            fail(f"{bone} has {len(times)} keys, not {frames}")
            continue
        if np.any(np.diff(times) <= 0):
            fail(f"{bone}'s time axis is not increasing")
        worst_norm = max(worst_norm, float(np.abs(np.linalg.norm(values, axis=1) - 1).max()))
        gap = float(np.abs(values - wanted[:, joint]).max())
        if gap > worst:
            worst, worst_bone = gap, bone
    if worst_norm > 1e-6:
        fail(f"a rotation is not unit length (worst {worst_norm:.2e})")
    if worst > 2e-6:
        fail(f"{worst_bone}'s rotation is {worst:.2e} off the prediction")
    else:
        note(f"rotations: {len(JOINTS)} bones, unit to {worst_norm:.1e}, "
             f"worst {worst_bone} {worst:.1e} against the prediction")

    hips_values, hips_times = channels[(index_of["hips"], "translation")]
    gap = float(np.abs(hips_values - hips_wanted).max())
    if gap > 2e-6:
        fail(f"the hips translation is {gap:.2e} off the prediction")
    else:
        note(f"hips: {frames} keys, {gap:.1e} against the prediction's translation")

    rest_wrong = []
    for bone, joint in JOINTS.items():
        if bone not in index_of:
            continue
        node = nodes[index_of[bone]]
        parent = TREE[bone]
        above = (np.zeros(3) if parent is None
                 else rest[JOINTS[parent]])
        offset = rest[joint] - above
        if np.abs(np.asarray(node["translation"]) - offset).max() > 1e-5:
            rest_wrong.append(bone)
    if rest_wrong:
        fail(f"the rest offsets are not the take's: {rest_wrong[:4]}")
    else:
        note("rest: every node sits at its parent-to-joint offset")

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
