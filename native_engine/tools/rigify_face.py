"""Drive a generated Rigify Human face rig from the project's ARKit-52 track.

The Human metarig carries `faces.super_face` on its `face` bone. Once Rigify has
generated the rig, the face controls live in the `Face`, `Face (Primary)` and
`Face (Secondary)` bone collections: the 83 face DEF bones are STRETCH_TO the tweak
controls, so the face is shaped by moving (translating) the tweak controls; `jaw_master`
is rotated to open the jaw and `eye.L`/`eye.R` are moved to aim the eyes.

`rigify_face_map.json` (models/face) holds the ARKit-52 -> control table in armature
space (character faces -Y, up +Z, left +X); entries whose ARKit name ends `_L` mirror
to `_R` (control `.L` -> `.R`, translation x flips, rotation axis (x, y, z) ->
(x, -y, -z)).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

# Controls that only exist on a generated Rigify Human face rig.
DETECT = ('jaw_master', 'lid.T.L.002', 'brow.T.L.002')


def load_map(path):
    """The mapping entries, with the `_L` entries mirrored to their `_R` twins."""
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    entries = []
    for entry in document.get('entries') or []:
        if not isinstance(entry, dict):
            continue
        entries.append(dict(entry))
        arkit = str(entry.get('arkit', ''))
        if not arkit.endswith('_L'):
            continue
        twin = dict(entry)
        twin['arkit'] = arkit[:-2] + '_R'
        control = str(entry.get('control', ''))
        twin['control'] = control.replace('.L', '.R') if '.L' in control else control
        if 'vec' in entry and isinstance(entry['vec'], list) and len(entry['vec']) == 3:
            vec = entry['vec']
            twin['vec'] = [-float(vec[0]), float(vec[1]), float(vec[2])]
        if 'axis' in entry and isinstance(entry['axis'], list) and len(entry['axis']) == 3:
            axis = entry['axis']
            twin['axis'] = [float(axis[0]), -float(axis[1]), -float(axis[2])]
        entries.append(twin)
    return entries


def has_rigify_face(armature):
    """True when the armature carries a generated Rigify Human face rig."""
    if armature is None or armature.type != 'ARMATURE':
        return False
    bones = armature.data.bones
    return all(name in bones for name in DETECT)


def _rest_rotation(armature, name):
    return armature.data.bones[name].matrix_local.to_3x3()


def apply_rigify_face(armature, arkit_path, map_path, frame_offset=0, log=print):
    """Key the Rigify face controls from an ARKit track; returns the controls keyed."""
    arkit_path = Path(arkit_path)
    map_path = Path(map_path)
    if not arkit_path.is_file() or not map_path.is_file():
        return 0
    if not has_rigify_face(armature):
        return 0
    document = json.loads(arkit_path.read_text(encoding='utf-8'))
    names = document.get('names') or []
    weights = document.get('weights') or []
    if not names or not weights:
        return 0
    column = {name: index for index, name in enumerate(names)}
    pose = armature.pose.bones
    entries = []
    controls = set()
    for entry in load_map(map_path):
        name = entry.get('arkit')
        control = entry.get('control')
        if name is None or control is None or control not in pose:
            continue
        if name not in column:
            continue
        kind = entry.get('kind', 'translate')
        if kind == 'rotate':
            axis = entry.get('axis')
            if not isinstance(axis, list) or len(axis) != 3:
                continue
        else:
            vec = entry.get('vec')
            if not isinstance(vec, list) or len(vec) != 3:
                continue
        entries.append((column[name], control, kind, entry))
        controls.add(control)
    if not entries:
        return 0
    for control in controls:
        pose[control].rotation_mode = 'QUATERNION'
    rest = {control: _rest_rotation(armature, control) for control in controls}
    inverse = {control: rest[control].inverted() for control in controls}
    ordered = sorted(controls)
    if frame_offset > 0:
        for control in ordered:
            bone = pose[control]
            bone.location = (0.0, 0.0, 0.0)
            bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            bone.keyframe_insert(data_path='location', frame=0)
            bone.keyframe_insert(data_path='rotation_quaternion', frame=0)
    for frame_index, row in enumerate(weights):
        target_frame = frame_index + frame_offset
        move = {control: Vector((0.0, 0.0, 0.0)) for control in ordered}
        turn = {control: Matrix.Identity(3) for control in ordered}
        for col, control, kind, entry in entries:
            if col >= len(row):
                continue
            weight = float(row[col])
            if not weight:
                continue
            if kind == 'translate':
                vec = entry['vec']
                move[control] += Vector((float(vec[0]), float(vec[1]), float(vec[2]))) * weight
            else:
                axis = Vector(entry['axis']).normalized()
                angle = math.radians(float(entry.get('degrees', 0.0)) * weight)
                if angle:
                    turn[control] = Matrix.Rotation(angle, 3, axis) @ turn[control]
        for control in ordered:
            bone = pose[control]
            # Armature-space motion -> the bone's rest frame (its parents carry the pose).
            bone.location = inverse[control] @ move[control]
            bone.rotation_quaternion = (
                inverse[control] @ turn[control] @ rest[control]).to_quaternion()
            bone.keyframe_insert(data_path='location', frame=target_frame)
            bone.keyframe_insert(data_path='rotation_quaternion', frame=target_frame)
    if log is not None:
        log('@@RIGIFYFACE controls %d frames %d' % (len(ordered), len(weights)))
    return len(ordered)


def build_rigify_human(name='Rigify', collection_name='Rigify'):
    """Generate the Rigify Human rig (Super Face included) into the current scene.

    Returns the generated armature object (named `name`), or None when Blender's bundled
    Rigify add-on cannot be enabled. The metarig is removed after generating; the rig
    lands in its own collection so it stays apart from the character.
    """
    import importlib
    import sys

    import addon_utils

    script_dir = None
    for base in bpy.utils.script_paths():
        candidate = Path(base) / 'addons_core'
        if (candidate / 'rigify').is_dir():
            script_dir = candidate
            break
    if script_dir is not None and str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    try:
        addon_utils.enable('rigify', default_set=True, persistent=False)
    except Exception:  # noqa: BLE001 - a missing add-on is reported by the import below
        pass
    try:
        human = importlib.import_module('rigify.metarigs.human')
        generate = importlib.import_module('rigify.generate')
    except Exception as problem:  # noqa: BLE001
        print('@@RIGIFY face: Rigify add-on unavailable: %s' % problem, flush=True)
        return None
    before = set(bpy.data.objects)
    armature = bpy.data.armatures.new('metarig')
    metarig = bpy.data.objects.new('metarig', armature)
    bpy.context.scene.collection.objects.link(metarig)
    bpy.context.view_layer.objects.active = metarig
    metarig.select_set(True)
    human.create(metarig)
    bpy.ops.object.mode_set(mode='OBJECT')
    generate.generate_rig(bpy.context, metarig)
    rig = None
    for item in bpy.data.objects:
        if item.type == 'ARMATURE' and item != metarig and item not in before:
            rig = item
            break
    if rig is None:
        return None
    rig.name = name
    rig.data.name = name
    collection = bpy.data.collections.get(collection_name)
    if collection is None:
        collection = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(collection)
    for old in list(rig.users_collection):
        old.objects.unlink(rig)
    collection.objects.link(rig)
    for item in list(bpy.data.objects):
        if item == metarig or (item.type == 'ARMATURE' and item.name.startswith('RIG-') and item != rig):
            bpy.data.objects.remove(item, do_unlink=True)
    print('@@RIGIFY %s bones=%d' % (name, len(rig.data.bones)), flush=True)
    return rig
