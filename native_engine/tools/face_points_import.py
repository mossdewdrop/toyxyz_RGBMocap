"""Create the driver-point empties a face take describes, and key them.

Run inside Blender (4.5 or 5.1 — nothing here touches `Action.fcurves`, which 5.x moved):

    blender -b --factory-startup --python face_points_import.py -- \
        --input face_points.json --scale 0.063 --collection FacePoints

`face_points.json` is the `rgbmocap.facepoints/1` document the engine writes. Its point
positions are in **interocular distances**, so `--scale` is the target character's own
interocular distance in metres — the one number that makes one take fit any rig. Frames are
keyed with LINEAR interpolation because the points are sampled at the clip's own rate and a
Bezier curve would invent overshoot between samples.

The empties are the whole contract with the rig: a rig binds them however it likes (Copy
Location, a scale/distance driver, a shape-key driver curve). Nothing here assumes a
particular rig, and nothing is parented by name unless `--head` names a bone.
"""
import argparse
import json
import sys

import bpy


def parse() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="face_points.json")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="the character's interocular distance in metres")
    parser.add_argument("--collection", default="FacePoints")
    parser.add_argument("--head", default="", help="armature bone to parent the points to")
    parser.add_argument("--offset", default="0,0,0",
                        help="head-joint position in the scene, metres")
    parser.add_argument("--report", default="",
                        help="write what was made to this JSON, for a check or a user")
    # Blender runs several `--python` scripts against one argument list, so anything this
    # one does not own belongs to the next.
    return parser.parse_known_args(argv)[0]


def head_object(name: str):
    if not name:
        return None
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE" and name in obj.data.bones:
            return obj, obj.data.bones[name]
    return None


def main() -> int:
    options = parse()
    with open(options.input, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("schema") != "rgbmocap.facepoints/1":
        raise SystemExit("face_points_import: unexpected schema "
                         + str(document.get("schema")))
    points = document["points"]
    frames = document["frames"]
    offset = [float(value) for value in options.offset.split(",")]

    collection = bpy.data.collections.get(options.collection)
    if collection is None:
        collection = bpy.data.collections.new(options.collection)
        bpy.context.scene.collection.children.link(collection)

    parent = head_object(options.head)
    empties = []
    for index, point in enumerate(points):
        name = point["name"]
        existing = bpy.data.objects.get(name)
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = "SPHERE"
        empty.empty_display_size = 0.01 * options.scale / 0.063 if options.scale else 0.01
        collection.objects.link(empty)
        if parent is not None:
            armature, bone = parent
            empty.parent = armature
            empty.parent_type = "BONE"
            empty.parent_bone = bone.name
            # A bone-parented object is placed relative to the bone's tail, so the offset
            # the document gives (from the head joint) is applied as the local location.
            empty.location = [0.0, 0.0, 0.0]
        empties.append(empty)

    scene = bpy.context.scene
    scene.render.fps = int(round(float(document.get("fps", 30.0))))
    keyed = 0
    for frame in frames:
        number = int(frame["frame"])
        positions = frame["t"]
        if len(positions) != len(points):
            raise SystemExit("face_points_import: frame %d has %d points, expected %d"
                             % (number, len(positions), len(points)))
        for index, empty in enumerate(empties):
            local = [positions[index][axis] * options.scale + offset[axis] for axis in range(3)]
            if parent is not None:
                # Relative to the head joint the document already anchors at.
                local = [positions[index][axis] * options.scale for axis in range(3)]
            empty.location = local
            empty.keyframe_insert(data_path="location", frame=number)
            keyed += 1
    # Linear, not Bezier: the points are sampled at the clip's rate, so any curve between
    # two samples would be an invention rather than an interpolation.
    for empty in empties:
        action = empty.animation_data.action if empty.animation_data else None
        if action is None:
            continue
        for layer in getattr(action, "layers", []):
            for strip in getattr(layer, "strips", []):
                for bag in getattr(strip, "channelbags", []):
                    for curve in bag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = "LINEAR"
        for curve in getattr(action, "fcurves", []):   # Blender 4.x
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"

    if options.report:
        # What was actually made, read back from the scene rather than from what the loop
        # above believed: a rig that silently dropped a key would otherwise pass unnoticed.
        made = []
        for empty in empties:
            action = empty.animation_data.action if empty.animation_data else None
            curves = []
            if action is not None:
                for layer in getattr(action, "layers", []):
                    for strip in getattr(layer, "strips", []):
                        for bag in getattr(strip, "channelbags", []):
                            curves.extend(bag.fcurves)
                curves.extend(getattr(action, "fcurves", []))
            made.append({
                "name": empty.name,
                "keys": len(curves[0].keyframe_points) if curves else 0,
                "linear": all(key.interpolation == "LINEAR" for curve in curves
                              for key in curve.keyframe_points),
                "first": [float(value) for value in empty.location],
            })
        with open(options.report, "w", encoding="utf-8") as handle:
            json.dump({"empties": made, "frames": len(frames), "scale": options.scale},
                      handle, indent=1)

    print("@@FACEPOINTS@@ empties=%d frames=%d keyed=%d scale=%.6f"
          % (len(empties), len(frames), keyed, options.scale))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
