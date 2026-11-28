"""Compare the animated local rotation of every bone, frame by frame, between an
FBX and a BVH written from the same take.

The earlier comparisons went wrong twice: comparing bone *heads read through
Blender* (the importer re-derives them), and comparing the BVH's local rotation
against the FBX's `PreRotation` alone (the FBX local is `PreRotation x curves`).
This reads both encodings the way the shipping check does and compares the full
animated local.

usage: python compare_locals.py <motion.bvh> <motion.fbx>
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "fc", ROOT / "native_engine" / "tools" / "check_fbx_export_cpp.py")
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)


def bvh_locals(path):
    joints, motion, count = fc.read_bvh(path)
    names = [joint["name"] for joint in joints]
    locals_by_joint = []
    cursor = 0
    for joint in joints:
        width = len(joint["channels"])
        block = motion[:, cursor:cursor + width]
        cursor += width
        rotations = []
        for frame in range(count):
            rotation = np.eye(3)
            for slot, channel in enumerate(joint["channels"]):
                if channel.endswith("position"):
                    continue
                rotation = rotation @ Rotation.from_euler(
                    channel[0], block[frame, slot], degrees=True).as_matrix()
            rotations.append(rotation)
        locals_by_joint.append(np.array(rotations))
    return names, count, locals_by_joint


def fbx_locals(path):
    parser = fc.load_parser()
    version, nodes, raw = parser.parse(path)
    objects = [node for node in nodes if node[0] == "Objects"][0]
    models, curves = {}, {}
    for name, props, children in objects[2]:
        if name == "Model":
            identifier = int(props[0])
            if not 1000 <= identifier < 3000:
                continue
            entry = {"name": props[1].split(chr(0))[0], "prerotation": None}
            for child_name, _, grandchildren in children:
                if child_name != "Properties70":
                    continue
                for prop_name, prop, _ in grandchildren:
                    if prop_name == "P" and prop[0] == "PreRotation":
                        entry["prerotation"] = np.array(prop[4:7], dtype=float)
            models[identifier] = entry
        elif name == "AnimationCurve":
            default, keys = 0.0, None
            for child_name, child_props, _ in children:
                if child_name == "Default":
                    default = float(child_props[0])
                elif child_name == "KeyValueFloat":
                    keys = np.asarray(child_props[0], dtype=float)
            curves[int(props[0])] = {"default": default, "keys": keys}

    connections = [node for node in nodes if node[0] == "Connections"][0]
    # A rotation curve hangs *two* hops from its model: AnimationCurve --(d|X ...)-->
    # AnimationCurveNode --(Lcl Rotation)--> Model. Keying the curves by the curve node's
    # own id therefore reads nothing for any bone, which is what made every bone in the
    # written file look static to this comparison.
    curve_nodes = {int(props[0]) for name, props, _ in objects[2]
                   if name == "AnimationCurveNode"}
    # Two passes, because a curve's connection can appear before its curve node's own
    # connection to the model. A bone has one curve node per property, and the hips has
    # both translation and rotation, so only `Lcl Rotation` may claim the axes.
    model_of_node = {}
    for name, props, _ in connections[2]:
        if len(props) < 4 or not isinstance(props[3], str):
            continue
        child, parent, prop = int(props[1]), int(props[2]), props[3]
        if child in curve_nodes and parent in models and prop == "Lcl Rotation":
            model_of_node[child] = parent
    axis_curves = {}
    for name, props, _ in connections[2]:
        if len(props) < 4 or not isinstance(props[3], str):
            continue
        child, parent, prop = int(props[1]), int(props[2]), props[3]
        if prop.startswith("d|") and child in curves and parent in model_of_node:
            axis_curves.setdefault(model_of_node[parent], {})[prop[2]] = child

    count = max([len(curve["keys"]) for curve in curves.values()
                 if curve["keys"] is not None], default=1)
    names, locals_by_joint = [], []
    for identifier in sorted(models):
        names.append(models[identifier]["name"])
        rotation = np.tile(np.eye(3), (count, 1, 1))
        pre = models[identifier]["prerotation"]
        if pre is not None and np.any(pre):
            rotation = rotation @ Rotation.from_euler("xyz", pre, degrees=True).as_matrix()
        axes = {}
        for axis, curve_id in axis_curves.get(identifier, {}).items():
            curve = curves.get(curve_id, {"default": 0.0, "keys": None})
            values = (curve["keys"] if curve["keys"] is not None
                      else np.full(count, curve["default"]))
            axes[axis] = np.asarray(values, dtype=float)
        euler = np.stack([axes.get(axis, np.zeros(count)) for axis in "XYZ"], axis=1)
        rotation = rotation @ Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
        locals_by_joint.append(rotation)
    return names, count, locals_by_joint


def main() -> int:
    bvh_path, fbx_path = Path(sys.argv[1]), Path(sys.argv[2])
    bvh_names, bvh_count, bvh = bvh_locals(bvh_path)
    fbx_names, fbx_count, fbx = fbx_locals(fbx_path)
    print(f"bvh: {len(bvh_names)} joints x {bvh_count} frames; "
          f"fbx: {len(fbx_names)} bones x {fbx_count} frames")
    shared = [name for name in bvh_names if name in fbx_names]
    worst = (0.0, "", 0, 0.0)
    for name in shared:
        a = bvh[bvh_names.index(name)]
        b = fbx[fbx_names.index(name)]
        frames = min(len(a), len(b))
        for frame in range(frames):
            difference = float(np.abs(a[frame] - b[frame]).max())
            if difference > worst[0]:
                euler = Rotation.from_matrix(a[frame]).as_euler("ZXY", degrees=True)
                worst = (difference, name, frame, float(np.abs(euler).sum()))
    print(f"worst local difference: {worst[0]:.4f} on {worst[1]} frame {worst[2]}")
    for name in ("Hips", "jnt_002", "jnt_004", "jnt_174", "jnt_012"):
        if name in bvh_names and name in fbx_names:
            a = bvh[bvh_names.index(name)][0]
            b = fbx[fbx_names.index(name)][0]
            print(f"  {name} frame0: bvh euler ZXY="
                  f"{np.round(Rotation.from_matrix(a).as_euler('ZXY', degrees=True), 1)} "
                  f"fbx euler XYZ="
                  f"{np.round(Rotation.from_matrix(b).as_euler('XYZ', degrees=True), 1)} "
                  f"diff={np.abs(a - b).max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
