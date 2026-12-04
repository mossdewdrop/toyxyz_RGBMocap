"""Portable Blender project builder: source animation(s), source video and camera.

Run by Blender itself, not by the engine:

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
            --python blend_export_scene.py -- <bundle folder>

The folder holds the animations, `video.mp4`, `blend-job.json` and optionally
`camera.npy` and a skinned surface; this script writes `<target>.blend` beside
them. One actor gives the reference's single-take project
(`mocap/blend_export_scene.py`); a cast gives the shared-scene layout of
`mocap/blend_multicam_scene.py` — one camera, one timeline, and one editable
skeleton per person, with the body skinned to it when the bundle carries a surface.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def progress(current, total, message):
    print('@@BLEND@@' + json.dumps(dict(current=current, total=total, message=message)),
          flush=True)


folder = Path(sys.argv[sys.argv.index('--') + 1])
job = json.loads((folder / 'blend-job.json').read_text(encoding='utf-8'))
progress(0, 0, 'Importing source animation')
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
fps = float(job['fps'])
scene.render.fps = round(fps)
scene.render.fps_base = round(fps) / fps
scene.render.resolution_x = job['width']
scene.render.resolution_y = job['height']
scene.render.resolution_percentage = 100
start = 1 if job['prepend_tpose'] else 0
scene.frame_start = 0
scene.frame_end = job['frames'] - 1 + start
scene.unit_settings.system = 'METRIC'
scene.unit_settings.scale_length = 1

actors = job.get('actors') or [dict(name='Source motion', fbx='animation.fbx',
                                   first=0, end=job['frames'])]
shared = bool(job.get('scene')) and len(actors) > 1


def collection(name):
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    return group


def load_mmd_addon():
    """MMD Tools, from the copy that ships beside this script."""
    import addon_utils
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    for name in [item for item in list(sys.modules)
                 if item == 'opencc' or item.startswith('opencc.')]:
        del sys.modules[name]
    import opencc  # noqa: F401  (the pure-Python build beside the addon)
    import mmd_tools  # noqa: F401
    addon_utils.enable('mmd_tools', default_set=False, persistent=False)


def _arkit_key(name):
    flat = ''.join(letter for letter in name.lower() if letter not in '_- .')
    for word in ('left', 'right'):
        if flat.endswith(word) and len(flat) > len(word):
            return flat[:-len(word)] + '|' + word
    if len(flat) > 1 and flat[-1] in 'lr':
        return flat[:-1] + '|' + ('left' if flat[-1] == 'l' else 'right')
    return flat + '|'


def apply_face_arkit(meshes, arkit_path, frame_offset):
    """Key ARKit 52 blendshape weights onto every mesh that carries matching shape keys."""
    if not arkit_path.is_file():
        return 0
    document = json.loads(arkit_path.read_text(encoding='utf-8'))
    names = document.get('names') or []
    weights = document.get('weights') or []
    if not names or not weights:
        return 0
    total_keyed = 0
    for mesh_obj in meshes:
        if mesh_obj.type != 'MESH' or mesh_obj.data.shape_keys is None:
            continue
        blocks = mesh_obj.data.shape_keys.key_blocks
        lookup = {_arkit_key(block.name): block for block in blocks}
        matched = []
        for col, name in enumerate(names):
            block = blocks.get(name) or lookup.get(_arkit_key(name))
            if block is not None:
                matched.append((col, block))
        if not matched:
            continue
        if frame_offset > 0:
            for _, block in matched:
                block.value = 0.0
                block.keyframe_insert(data_path='value', frame=0)
        for frame_idx, row in enumerate(weights):
            target_frame = frame_idx + frame_offset
            for col, block in matched:
                if col < len(row):
                    block.value = float(row[col])
                    block.keyframe_insert(data_path='value', frame=target_frame)
        total_keyed += len(matched)
    return total_keyed


def import_character(actor, first, end, group):
    """The imported character (PMX/VRM/GLB/FBX): its own mesh and rig, driven by the retargeted take.

    The take's bones carry the same names, but the FBX importer and mmd_tools rebuild the
    skeleton under different rest conventions (most parent rests come out as 180-degree
    rotations), so a Copy Transforms constraint would hand the model bones world rotations
    built on the wrong rest and the mesh would twist apart as soon as the pose left T.
    Instead the per-frame world delta is baked onto the model's own bones: for every
    frame, delta = posed_driver @ rest_driver^-1 in world space, the model bone receives
    delta @ rest_model, decomposed into that bone's own matrix_basis. That is
    convention-free and leaves a plainly keyed armature — editable, no driver, no
    constraints (the character's own MMD leg IK and the take's solvers go with them:
    the bake is the final pose).
    """
    info = actor['character']
    model_rel = info.get('file') or info.get('pmx')
    model_path = folder / model_rel
    suffix = model_path.suffix.lower()
    before = set(scene.objects)
    if suffix in ('.pmx', '.pmd'):
        load_mmd_addon()
        # rename_bones=False keeps the PMX's native names (右ひざ style): the take was
        # written from rig_import, which also keeps native names — with mmd_tools' default
        # renaming (.L/.R style) the per-bone name match below would drop to a fraction.
        bpy.ops.mmd_tools.import_model(filepath=str(model_path),
                                       types={'MESH', 'ARMATURE'}, scale=0.08, clean_model=True,
                                       log_level='ERROR', rename_bones=False)
    elif suffix in ('.vrm', '.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=str(model_path))
    elif suffix == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(model_path),
                                 automatic_bone_orientation=False, use_prepost_rot=True,
                                 ignore_leaf_bones=True)
    else:
        raise ValueError('Unsupported character format: ' + suffix)
    character = set(scene.objects) - before
    arms = [item for item in character if item.type == 'ARMATURE']
    if len(arms) != 1:
        raise ValueError('The character did not import as one armature')
    model = arms[0]
    driver_before = set(scene.objects)
    bpy.ops.import_scene.fbx(filepath=str(folder / info['take']),
                             anim_offset=first,
                             automatic_bone_orientation=False, use_prepost_rot=True,
                             ignore_leaf_bones=True)
    driver_objects = set(scene.objects) - driver_before
    drivers = [item for item in driver_objects if item.type == 'ARMATURE']
    if len(drivers) != 1:
        raise ValueError('The character take did not import as one armature')
    driver = drivers[0]
    for bone in model.pose.bones:
        for existing in list(bone.constraints):
            bone.constraints.remove(existing)
        bone.rotation_mode = 'QUATERNION'
    rest_m = {name: b.bone.matrix_local for name, b in model.pose.bones.items()}
    rest_d = {name: driver.pose.bones[name].bone.matrix_local
              for name in rest_m if name in driver.pose.bones.keys()}
    names = [name for name in rest_m if name in rest_d]
    parent_of = {name: b.parent.name if b.parent else None
                 for name, b in model.pose.bones.items()}
    rest_world = {name: model.matrix_world @ rest_m[name] for name in names}
    rest_world_inv = {name: (driver.matrix_world @ rest_d[name]).inverted()
                      for name in names}
    rest_m_inv = {name: rest_m[name].inverted() for name in names}
    # pose(b) = pose(parent) @ rest_relative @ basis with rest_relative = L(parent)^-1 @ L(b),
    # so basis = rest_relative^-1 @ pose(parent)^-1 @ pose(b); rest_relative^-1 == `offset`.
    rest_offset = {name: rest_m[name].inverted() @ rest_m[parent_of[name]]
                   for name in names if parent_of[name] in rest_d}
    driver_world = driver.matrix_world
    model_world_inv = model.matrix_world.inverted()
    channels = {name: ([], [], []) for name in names}
    # The take's keyed range is this actor's window (the import offset placed it there).
    driver_curves = []
    if driver.animation_data and driver.animation_data.action:
        driver_curves = action_curves(driver.animation_data.action)
    points = [point.co[0] for curve in driver_curves for point in curve.keyframe_points]
    first_frame = int(min(points)) if points else first + start
    last_frame = int(max(points)) if points else end + start
    for frame in range(first_frame, last_frame + 1):
        if (frame - first_frame) % 200 == 0:
            progress(frame - first_frame, last_frame - first_frame + 1,
                     'Baking character motion')
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        posed = {}
        for name in names:
            delta = (driver_world @ driver.pose.bones[name].matrix) @ rest_world_inv[name]
            posed[name] = model_world_inv @ (delta @ rest_world[name])
        parent_inv = {}
        for name in names:
            parent = parent_of[name]
            if parent not in posed:
                basis = rest_m_inv[name] @ posed[name]
            else:
                if parent not in parent_inv:
                    parent_inv[parent] = posed[parent].inverted()
                basis = rest_offset[name] @ parent_inv[parent] @ posed[name]
            bone = model.pose.bones[name]
            bone.matrix_basis = basis
            loc, quat, scale = channels[name]
            loc.append(tuple(bone.location))
            rotation = bone.rotation_quaternion.copy()
            # Keep the quaternion on one hemisphere so the curves do not flip.
            if quat and rotation.dot(quat[-1]) < 0:
                rotation.negate()
                bone.rotation_quaternion = rotation
            quat.append(tuple(bone.rotation_quaternion))
            scale.append(tuple(bone.scale))
    action = bpy.data.actions.new((info.get('name') or 'Character') + ' motion')
    slot = action.slots.new(id_type='OBJECT', name=model.name)
    layer = action.layers.new(name='Motion')
    strip = layer.strips.new(type='KEYFRAME')
    bag = strip.channelbags.new(slot)
    model.animation_data_create()
    model.animation_data.action = action
    model.animation_data.action_slot = slot
    keyed = 0
    for name in names:
        loc, quat, scale = channels[name]
        frames = len(loc)
        for path_name, values, count in (('location', loc, 3),
                                         ('rotation_quaternion', quat, 4),
                                         ('scale', scale, 3)):
            for index in range(count):
                curve = bag.fcurves.new(data_path=f'pose.bones["{name}"].{path_name}',
                                        index=index)
                curve.keyframe_points.add(frames)
                flat = [0.0] * (frames * 2)
                for i, value in enumerate(values):
                    flat[i * 2] = float(first_frame + i)
                    flat[i * 2 + 1] = float(value[index])
                curve.keyframe_points.foreach_set('co', flat)
                linear = (curve.keyframe_points[0].bl_rna.properties['interpolation']
                          .enum_items['LINEAR'].value)
                curve.keyframe_points.foreach_set('interpolation', [linear] * frames)
                curve.update()
                keyed += frames
    for item in driver_objects:
        bpy.data.objects.remove(item, do_unlink=True)
    bpy.data.orphans_purge()
    for item in character:
        for old_group in list(item.users_collection):
            old_group.objects.unlink(item)
        group.objects.link(item)
    face_keyed = 0
    if job.get('face_arkit'):
        face_keyed = apply_face_arkit(character, folder / job['face_arkit'], first + start)
    print('@@CHARACTER', info.get('name', ''), 'kind', suffix, 'bones', len(names),
          'keys', keyed, 'face_keys', face_keyed, flush=True)
    return model, face_keyed


def move(obj, group):
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    group.objects.link(obj)


def action_curves(action):
    """The curves of an action, on either side of Blender 4.4's layering split."""
    curves = getattr(action, 'fcurves', None)
    if curves is not None:
        return curves
    collected = []
    for layer in getattr(action, 'layers', []):
        for strip in layer.strips:
            for bag in getattr(strip, 'channelbags', []):
                collected.extend(bag.fcurves)
    return collected


def visibility(obj, first, end):
    """Hidden outside its own take, so actors with different windows never overlap."""
    for frame, hidden in ((-1, True), (first, False), (end, True)):
        for prop in ('hide_viewport', 'hide_render'):
            setattr(obj, prop, hidden)
            obj.keyframe_insert(data_path=prop, frame=frame)
    if obj.animation_data and obj.animation_data.action:
        for curve in action_curves(obj.animation_data.action):
            if curve.data_path in ('hide_viewport', 'hide_render'):
                for point in curve.keyframe_points:
                    point.interpolation = 'CONSTANT'


rigs = collection('Reference skeletons') if shared else scene.collection
bodies = collection('Animated bodies') if shared else scene.collection
for index, actor in enumerate(actors):
    progress(index, len(actors), 'Building animated body: ' + actor['name'])
    first = int(actor.get('first', 0))
    end = int(actor.get('end', job['frames']))
    if actor.get('character'):
        _, face_keyed = import_character(actor, first, end, bodies)
        if face_keyed > 0:
            scene['RGBMoCap face'] = f'ARKit blendshapes keyed ({face_keyed} channels)'
        continue
    before = set(scene.objects)
    bpy.ops.import_scene.fbx(filepath=str(folder / actor['fbx']),
                             anim_offset=first,
                             automatic_bone_orientation=False, use_prepost_rot=True,
                             ignore_leaf_bones=True)
    imported = set(scene.objects) - before
    armatures = [item for item in imported if item.type == 'ARMATURE']
    if len(armatures) != 1:
        raise ValueError('Expected one exported source armature per actor')
    arm = armatures[0]
    for item in imported:
        move(item, rigs)
        item.show_in_front = False
        if shared and (first != 0 or end != job['frames']):
            visibility(item, first + start, end + start)
    if not shared:
        arm.show_in_front = True
        arm.data.display_type = 'OCTAHEDRAL'
    if not actor.get('geometry'):
        continue
    # The body is skinned to the armature it belongs to: the model's own per-vertex
    # weights, one vertex group per bone, deformed by an Armature modifier. Nothing
    # is baked, so the mesh follows the bones the way a character rig does.
    import numpy as np
    with np.load(folder / actor['geometry'], allow_pickle=False) as geometry:
        vertices = geometry['vertices']
        faces = geometry['faces']
        weights = geometry['weights']
        names = str(geometry['names']).split('\n')
    if weights.shape[0] != vertices.shape[0] or weights.shape[1] != len(names):
        raise ValueError('The skinned surface does not match its bone list')
    mesh = bpy.data.meshes.new(actor['name'])
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj = bpy.data.objects.new(actor['name'] + ' body', mesh)
    bodies.objects.link(obj)
    color = tuple(actor.get('color') or (0.85, 0.85, 0.88)) + (1.0,)
    material = bpy.data.materials.new(actor['name'] + ' color')
    material.diffuse_color = color
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = color
        bsdf.inputs['Roughness'].default_value = 0.65
    mesh.materials.append(material)
    obj.color = color
    bones = {bone.name: bone for bone in arm.data.bones}
    groups = []
    for name in names:
        if name not in bones:
            raise ValueError('The skeleton is missing the bone "' + name + '"')
        groups.append((obj.vertex_groups.new(name=name), name))
    for vertex, row in enumerate(weights):
        for bone, (group, name) in enumerate(groups):
            value = float(row[bone])
            if value <= 0.0:
                continue
            # `add` takes one weight for a batch, so the weights are set per vertex.
            group.add([vertex], value, 'REPLACE')
    modifier = obj.modifiers.new('Armature', 'ARMATURE')
    modifier.object = arm
    modifier.use_vertex_groups = True
    modifier.use_bone_envelopes = False
    obj.parent = arm
    if shared and (first != 0 or end != job['frames']):
        visibility(obj, first + start, end + start)

camera = bpy.data.cameras.new('Source video camera')
obj = bpy.data.objects.new(camera.name, camera)
scene.collection.objects.link(obj)
scene.camera = obj
# FBX Y-up world -> Blender Z-up; CV camera (+Z forward, +Y down) -> Blender camera.
world = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
cv = Matrix.Diagonal((1, -1, -1, 1))
obj.matrix_world = world @ Matrix(job['world_to_camera']).inverted() @ cv
if job.get('camera_track'):
    import numpy as np
    track = np.load(folder / job['camera_track'], allow_pickle=False, mmap_mode='r')
    if track.shape != (job['frames'], 4, 4):
        raise ValueError('Invalid camera track length')
    obj.rotation_mode = 'QUATERNION'
    previous = None
    for frame in range(job['frames']):
        if frame % 100 == 0:
            progress(frame, job['frames'], 'Baking camera animation')
        matrix = world @ Matrix(track[frame].tolist()).inverted() @ cv
        location, rotation, scale = matrix.decompose()
        # Keep the quaternion on one hemisphere so the curves do not flip.
        if previous is not None and rotation.dot(previous) < 0:
            rotation.negate()
        obj.location = location
        obj.rotation_quaternion = rotation
        previous = rotation.copy()
        obj.keyframe_insert(data_path='location', frame=frame + start)
        obj.keyframe_insert(data_path='rotation_quaternion', frame=frame + start)
        if frame == 0 and start:
            obj.keyframe_insert(data_path='location', frame=0)
            obj.keyframe_insert(data_path='rotation_quaternion', frame=0)
    if hasattr(track, '_mmap'):
        track._mmap.close()
    # A still camera needs no interpolation; a moving one is played as baked keys.
    action = obj.animation_data.action if obj.animation_data else None
    if action is not None:
        curves = getattr(action, 'fcurves', None)
        if curves is None:
            # Blender 4.4+ keeps curves inside action layers and slots.
            layers = getattr(action, 'layers', [])
            curves = []
            for layer in layers:
                for strip in layer.strips:
                    for bag in getattr(strip, 'channelbags', []):
                        curves.extend(bag.fcurves)
        for curve in curves:
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'

k = job['K']
width = job['width']
height = job['height']
camera.type = 'PERSP'
camera.sensor_fit = 'HORIZONTAL'
camera.sensor_width = 36
camera.lens = k[0][0] * 36 / width
ratio = k[0][0] / k[1][1]
scene.render.pixel_aspect_x = max(1., 1. / ratio)
scene.render.pixel_aspect_y = max(1., ratio)
camera.shift_x = (width / 2 - k[0][2]) / width
camera.shift_y = (k[1][2] - height / 2) * ratio / width
camera.clip_start = .01
camera.clip_end = 10000
camera.show_background_images = True
background = camera.background_images.new()
background.source = 'IMAGE'
clip = bpy.data.images.load(str(folder / 'video.mp4'))
clip.filepath = '//video.mp4'
background.image = clip
# The bundle keeps the whole source clip, so the take's first frame is where the
# animation starts: `video_offset` is how many clip frames come before it.
background.image_user.frame_start = start - int(job.get('video_offset', 0))
background.image_user.frame_duration = job['frames']
background.image_user.use_auto_refresh = True
background.image_user.use_cyclic = False
background.alpha = 1
background.display_depth = 'BACK'
background.frame_method = 'FIT'
scene['RGBMoCap video start'] = start
scene['RGBMoCap camera'] = job.get('camera_mode', 'Stored reference camera')
scene['RGBMoCap video'] = 'Keep video.mp4 next to this Blender project'
if job.get('mesh'):
    scene['RGBMoCap surface'] = 'SMPL-H body skinned to its rig (Armature modifier)'
for actor in actors:
    if actor.get('character'):
        scene['RGBMoCap character'] = 'MMD character: ' + actor.get('name', '')
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.region_3d.view_perspective = 'CAMERA'
            space.overlay.show_floor = False
            space.overlay.show_axis_x = False
            space.overlay.show_axis_y = False
for item in bpy.context.selected_objects:
    item.select_set(False)
if not shared:
    first_arm = next(item for item in scene.objects if item.type == 'ARMATURE')
    first_arm.select_set(True)
    bpy.context.view_layer.objects.active = first_arm
scene.frame_set(start)
progress(0, 0, 'Saving portable Blender project')
bpy.ops.wm.save_as_mainfile(filepath=str(folder / job['target']), check_existing=False,
                            compress=True)
