"""Read a written take FBX back in Blender and report its structure.

The structure half of B5's acceptance — "re-imports in Blender with bone count, names,
hierarchy and animated endpoints intact" — is the half Blender can be trusted for. Bone
*positions* cannot (the importer re-derives a head from its own roll and length, which is why
`fbx_probe_positions.py` was abandoned as a comparison), but a bone's name, its parent and
whether the file carries an action are facts about the file.

Prints one line of JSON so the check compares without parsing Blender's own output.

usage: blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
                --python fbx_armature_probe.py -- <file.fbx>
"""
import json
import sys

import bpy


def action_curves(action) -> list:
    """The action's curves on either animation API.

    Blender 4.4 replaced `Action.fcurves` with slotted actions (`layers -> strips ->
    channelbags`), and this tree must run on both, so the shape is detected rather than
    assumed — the round-2 risks section already says no script may touch `fcurves` directly.
    """
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    curves = []
    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for slot in getattr(action, "slots", []):
                bag = strip.channelbag(slot) if hasattr(strip, "channelbag") else None
                if bag is not None:
                    curves.extend(bag.fcurves)
    return curves


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        print(json.dumps({"error": "no fbx given"}))
        return 2
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=argv[0])

    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        print(json.dumps({"error": f"{len(armatures)} armatures"}))
        return 1
    armature = armatures[0]
    bones = [{"name": bone.name, "parent": bone.parent.name if bone.parent else None}
             for bone in armature.data.bones]

    actions = []
    for action in bpy.data.actions:
        curves = action_curves(action)
        paths = sorted({curve.data_path for curve in curves})
        # The importer keys a location on nearly every bone, so "has a location curve" proves
        # nothing. How far a bone *moves* does: the root carries the take's travel, and a still
        # rig would show none anywhere. Reported as the top movers, with `_end` markers ignored.
        travel = {}
        for curve in curves:
            if not curve.data_path.endswith(".location") or curve.keyframe_points is None:
                continue
            name = curve.data_path.split('"')[1]
            if name.endswith("_end"):
                continue
            values = [point.co[1] for point in curve.keyframe_points]
            if len(values) < 2:
                continue
            span = max(values) - min(values)
            travel[name] = max(travel.get(name, 0.0), span)
        movers = sorted(((name, round(span, 6)) for name, span in travel.items()),
                        key=lambda item: -item[1])[:5]
        actions.append({"name": action.name, "curves": len(curves), "paths": paths[:6],
                        "frames": list(action.frame_range), "movers": movers})

    print(json.dumps({"armature": armature.name, "bones": bones, "actions": actions}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
