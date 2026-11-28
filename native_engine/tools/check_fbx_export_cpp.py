"""Check that the FBX deliverable describes the same take as the BVH.

`export_flow --fbx` writes both files from one retargeted motion. This runs it on
a recorded project, then forward-kinematics each file independently - the BVH
from its channel names and offsets, the FBX from its node translations,
PreRotation and keyed curves - and compares the 52 joint positions frame by
frame. Two separate encodings agreeing on the world pose is what makes the FBX
export trustworthy; the writer format itself is covered by check_fbx_cpp.py.

It runs the same comparison twice, with and without `--symmetric`, because that flag
has to reach both files: the export dialog sends one `symmetric` for the pair, and the
FBX kept the unsymmetric bind for a while after the BVH learned to mirror. The two
files then described poses 46 mm apart, which this comparison is what notices.

usage: check.cmd check_fbx_export_cpp.py [--project <dir>]
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"
LIMIT = 5e-5   # metres; the BVH writes six decimals


def load_parser():
    spec = importlib.util.spec_from_file_location(
        "check_fbx", ROOT / "native_engine" / "tools" / "check_fbx_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- BVH --------------------------------------------------------------------
def read_bvh(path: Path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    joints, stack, index = [], [], 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("MOTION"):
            break
        if line.startswith("ROOT") or line.startswith("JOINT"):
            name = line.split()[1]
            joints.append({"name": name, "offset": [0.0, 0.0, 0.0], "channels": [],
                           "parent": stack[-1] if stack else -1})
            stack.append(len(joints) - 1)
        elif line.startswith("End Site"):
            while lines[index] != "}":
                index += 1
        elif line.startswith("OFFSET") and stack:
            joints[stack[-1]]["offset"] = [float(value) for value in line.split()[1:4]]
        elif line.startswith("CHANNELS") and stack:
            joints[stack[-1]]["channels"] = line.split()[2:]
        elif line == "}" and stack:
            stack.pop()
        index += 1
    motion = []
    while not lines[index].startswith("Frames:"):
        index += 1
    count = int(lines[index].split()[1])
    index += 2  # Frames, Frame Time
    for line in lines[index:index + count]:
        motion.append([float(value) for value in line.split()])
    return joints, np.array(motion), count


def bvh_positions(joints, motion) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    count = len(motion)
    world = np.tile(np.eye(4), (count, len(joints), 1, 1))
    cursor = 0
    for index, joint in enumerate(joints):
        channels = joint["channels"]
        width = len(channels)
        block = motion[:, cursor:cursor + width]
        cursor += width
        offset = np.array(joint["offset"], dtype=float)
        translation = np.tile(offset, (count, 1))
        rotation = np.tile(np.eye(3), (count, 1, 1))
        axes, order = [], []
        for slot, channel in enumerate(channels):
            if channel.endswith("position"):
                translation[:, "XYZ".index(channel[0])] = block[:, slot]
            else:
                order.append(channel[0])
                axes.append(block[:, slot])
        if order:
            # BVH channels rotate about the local axes in the listed order.
            for slot, axis in enumerate(order):
                step = Rotation.from_euler(axis, axes[slot], degrees=True).as_matrix()
                rotation = rotation @ step
        local = np.tile(np.eye(4), (count, 1, 1))
        local[:, :3, :3] = rotation
        local[:, :3, 3] = translation
        parent = joint["parent"]
        world[:, index] = local if parent < 0 else world[:, parent] @ local
    return world[:, :, :3, 3]


# --- FBX --------------------------------------------------------------------
def fbx_positions(nodes):
    from scipy.spatial.transform import Rotation

    objects = [node for node in nodes if node[0] == "Objects"][0]
    models, curves = {}, {}
    for name, props, children in objects[2]:
        if name == "Model":
            identifier = int(props[0])
            # Joints are 1000+index, leaf markers 3000+index and the armature
            # container 900, so the range is what separates them, not a 52-bone count
            # (a character take carries 149).
            if not 1000 <= identifier < 3000:
                continue
            values = {"translation": None, "prerotation": None,
                      "name": props[1].split(chr(0))[0]}
            for child_name, _, grandchildren in children:
                if child_name != "Properties70":
                    continue
                # The `P` records are the children of Properties70. Field 0 is the
                # property name and field 1 its TYPE; `PreRotation` is the one
                # property whose two differ, so the name is what has to match.
                for prop_name, prop, _ in grandchildren:
                    if prop_name != "P":
                        continue
                    if prop[0] == "Lcl Translation":
                        values["translation"] = np.array(prop[4:7], dtype=float)
                    elif prop[0] == "PreRotation":
                        values["prerotation"] = np.array(prop[4:7], dtype=float)
            models[identifier] = values
        elif name == "AnimationCurve":
            default, keys = 0.0, None
            for child_name, child_props, _ in children:
                if child_name == "Default":
                    default = float(child_props[0])
                elif child_name == "KeyValueFloat":
                    keys = np.asarray(child_props[0], dtype=float)
            curves[int(props[0])] = {"default": default, "keys": keys}

    connections = [node for node in nodes if node[0] == "Connections"][0]
    parents, curve_node, curve_axis, node_bone = {}, {}, {}, {}
    for name, props, _ in connections[2]:
        if len(props) < 3:
            continue
        kind, child, parent = props[0], int(props[1]), int(props[2])
        if kind == "OO":
            if child in models and parent in models:
                parents[child] = parent
            continue
        if len(props) < 4:
            continue
        if props[3].startswith("d|"):
            curve_node[child] = parent
            curve_axis[child] = props[3][2]
        else:
            node_bone[child] = (parent, props[3])

    def channel(node_id, count):
        axes = []
        for axis in "XYZ":
            for curve_id, owner in curve_node.items():
                if owner != node_id or curve_axis[curve_id] != axis:
                    continue
                curve = curves.get(curve_id, {"default": 0.0, "keys": None})
                values = (curve["keys"] if curve["keys"] is not None
                          else np.full(count, curve["default"]))
                axes.append(np.asarray(values, dtype=float))
                break
            else:
                axes.append(np.zeros(count))
        return np.stack(axes, axis=1)

    bones = sorted(models)
    index_of = {identifier: index for index, identifier in enumerate(bones)}
    track = {}
    for node_id, (identifier, property_name) in node_bone.items():
        track.setdefault(identifier, {})[property_name] = node_id
    count = max([len(curve["keys"]) for curve in curves.values() if curve["keys"] is not None],
                default=1)
    world = np.tile(np.eye(4), (count, len(bones), 1, 1))
    for identifier in bones:
        rotation = np.tile(np.eye(3), (count, 1, 1))
        prerotation = models[identifier]["prerotation"]
        if prerotation is not None and np.any(prerotation):
            rotation = rotation @ Rotation.from_euler("xyz", prerotation, degrees=True).as_matrix()
        driven = track.get(identifier, {})
        if "Lcl Rotation" in driven:
            angles = channel(driven["Lcl Rotation"], count)
            rotation = rotation @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        local = np.tile(np.eye(4), (count, 1, 1))
        local[:, :3, :3] = rotation
        if "Lcl Translation" in driven:
            local[:, :3, 3] = channel(driven["Lcl Translation"], count)
        elif models[identifier]["translation"] is not None:
            local[:, :3, 3] = models[identifier]["translation"]
        parent = parents.get(identifier)
        slot = index_of[identifier]
        if parent is None:
            world[:, slot] = local
        else:
            world[:, slot] = world[:, index_of[parent]] @ local
    return world[:, :, :3, 3], [models[identifier]["name"] for identifier in bones]


def run_case(project: Path, work: Path, symmetric: bool) -> list[str]:
    """Export one take and compare the two deliverables it writes.

    The symmetric case matters as much as the plain one: the dialog's checkbox reaches
    `export_flow` for both files, and until 2026-11-28 the BVH was rewritten while the FBX
    kept the unsymmetric bind. Because the FBX's animated positions are built from its own
    rest offsets, that showed up here as the two files describing different poses.
    """
    label = "symmetric rest" if symmetric else "plain take"
    suffix = "_symmetric" if symmetric else ""
    bvh_path, fbx_path = work / f"motion{suffix}.bvh", work / f"motion{suffix}.fbx"
    arguments = [str(EXE), "--model", str(MODEL),
                 "--prediction", str(project / "flow_prediction.npz"),
                 "--project", str(project), "--out", str(bvh_path), "--fbx", str(fbx_path)]
    if symmetric:
        arguments += ["--symmetric", "1"]
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"export_flow failed ({label}):\n{result.stderr}")
    tail = [line for line in result.stdout.strip().splitlines() if line.startswith("frames=")]
    print(f"  [{label}] " + (tail[-1] if tail else "exported"))

    joints, motion, frames = read_bvh(bvh_path)
    bvh_points = bvh_positions(joints, motion)
    module = load_parser()
    version, nodes, raw = module.parse(fbx_path)
    fbx_points, bones = fbx_positions(nodes)
    print(f"  [{label}] bvh: {len(joints)} joints, {frames} frames; fbx: {len(bones)} nodes, "
          f"{len(raw)} bytes")

    problems = []
    if len(bones) != 52:
        problems.append(f"the FBX carries {len(bones)} bones, not 52")
    # The two writers order the hierarchy independently, so match by bone name.
    bvh_slots = {joint["name"]: index for index, joint in enumerate(joints)}
    fbx_slots = {name: index for index, name in enumerate(bones)}
    if set(bvh_slots) != set(fbx_slots):
        problems.append(f"bone names differ: {sorted(set(bvh_slots) ^ set(fbx_slots))[:6]}")
    names = [name for name in bones if name in bvh_slots]
    order = [bvh_slots[name] for name in names]
    reordered = fbx_points[:, [fbx_slots[name] for name in names]]
    if bvh_points.shape[0] != reordered.shape[0]:
        problems.append(f"{bvh_points.shape[0]} BVH frames vs {reordered.shape[0]} FBX keys")
    shared = min(bvh_points.shape[0], reordered.shape[0])
    if not problems:
        # The FBX bind pose now stands on the body's soles while the BVH keeps the
        # foot-joint anchor (upstream `fbx_bind.prepare`, 2026-11-27). Only the bind
        # moves: every animated offset is expressed relative to it, so the take's
        # world positions must still agree exactly with the BVH.
        import re
        match = re.search(r"rest_sole_gap=([0-9.]+)", result.stdout or "")
        sole_gap = float(match.group(1)) if match else 0.0
        print(f"  [{label}] rest sole gap: {sole_gap:.4f} m")
        if not 0.005 <= sole_gap <= 0.05:
            problems.append(f"the sole gap is {sole_gap:.4f} m, outside the 5-50 mm a "
                            f"body's foot joint sits above its soles")
        aligned = bvh_points[:shared][:, order]
        difference = np.abs(aligned - reordered[:shared])
        worst = float(difference.max())
        print(f"  [{label}] world positions: max|diff|={worst:.3e} m (limit {LIMIT}), "
              f"mean={difference.mean():.3e} m")
        per_joint = difference.max(axis=(0, 2))
        for index in np.argsort(-per_joint)[:3]:
            print(f"    bone {names[index]:16s} max={per_joint[index]:.3e}")
        if worst > LIMIT:
            problems.append(f"the two files disagree by {worst:.3e} m")
        root_gap = float(difference[:, names.index("Hips")].max())
        print(f"  [{label}] root track: max|diff|={root_gap:.3e} m")
        if root_gap > 1e-6:
            problems.append(f"the root tracks differ by {root_gap:.3e} m")
    for problem in problems:
        print(f"  [{label}] " + problem)
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    options = parser.parse_args()
    project = Path(options.project)
    prediction = project / "flow_prediction.npz"
    if not prediction.is_file() or not MODEL.is_file():
        print(f"  skipped: {project} has no prediction or the SMPL-H model is absent")
        return 0
    work = Path(tempfile.mkdtemp(prefix="fbx_export_"))
    plain = run_case(project, work, symmetric=False)
    symmetric = run_case(project, work, symmetric=True)

    # The flag has to change the file, or the checkbox is decoration.
    same = (work / "motion.fbx").read_bytes() == (work / "motion_symmetric.fbx").read_bytes()
    print(f"  the flag changes the FBX: {'no -> FAIL' if same else 'yes -> OK'}")
    if same:
        symmetric.append("--symmetric wrote byte-identical FBX output")
    ok = not plain and not symmetric
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
