"""Read a written FBX back in Blender and print the bone heads it carries.

The gate for the character FBX: the file the retarget wrote must put the bones
where the BVH of the same take puts them. Prints one line of JSON so the check can
compare without parsing Blender's own output.

usage: blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
                --python fbx_probe_positions.py -- <file.fbx> <bone> [<bone> ...]
"""
import json
import sys

import bpy

arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
path = arguments[0]
wanted = arguments[1:]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=path, global_scale=1.0, use_prepost_rot=True,
                         ignore_leaf_bones=False, automatic_bone_orientation=False)
armatures = [item for item in bpy.data.objects if item.type == "ARMATURE"]
if not armatures:
    print("@@POSITIONS@@" + json.dumps({"error": "no armature in the file"}))
    raise SystemExit(1)
armature = armatures[0]
action = armature.animation_data.action if armature.animation_data else None
if action is None:
    print("@@POSITIONS@@" + json.dumps({"error": "the file has no animation"}))
    raise SystemExit(1)
start, end = (int(round(value)) for value in action.frame_range)
scene = bpy.context.scene
missing = [name for name in wanted if name not in armature.data.bones]
if missing:
    print("@@POSITIONS@@" + json.dumps({"error": "no such bones", "bones": missing}))
    raise SystemExit(1)

frames = []
for frame in range(start, end + 1):
    scene.frame_set(frame)
    evaluated = armature.evaluated_get(bpy.context.evaluated_depsgraph_get())
    positions = {}
    for name in wanted:
        # `data.bones` carries the rest pose; the posed head is on `pose.bones`.
        bone = evaluated.pose.bones.get(name)
        if bone is None:
            positions[name] = None
            continue
        head = evaluated.matrix_world @ bone.head
        positions[name] = [round(head.x, 6), round(head.y, 6), round(head.z, 6)]
    frames.append({"frame": frame, "positions": positions})
print("@@POSITIONS@@" + json.dumps({"bones": wanted, "frames": frames}))
