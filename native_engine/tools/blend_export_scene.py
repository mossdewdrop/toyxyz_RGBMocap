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


def import_character(actor, first, end, group):
    """The imported MMD character: its own mesh and rig, driven by the retargeted take.

    The take is the exported skeleton (same bone names, same rest pose, both from this PMX),
    so a Copy Transforms constraint per bone drives the character exactly, and nothing has to
    be baked: the character stays editable and the take stays the deliverable.
    """
    load_mmd_addon()
    before = set(scene.objects)
    bpy.ops.mmd_tools.import_model(filepath=str(folder / actor['character']['pmx']),
                                   types={'MESH', 'ARMATURE'}, scale=0.08, clean_model=True,
                                   log_level='ERROR')
    character = set(scene.objects) - before
    arms = [item for item in character if item.type == 'ARMATURE']
    if len(arms) != 1:
        raise ValueError('The MMD character did not import as one armature')
    model = arms[0]
    driver_before = set(scene.objects)
    bpy.ops.import_scene.fbx(filepath=str(folder / actor['character']['take']),
                             anim_offset=first,
                             automatic_bone_orientation=False, use_prepost_rot=True,
                             ignore_leaf_bones=True)
    driver_objects = set(scene.objects) - driver_before
    drivers = [item for item in driver_objects if item.type == 'ARMATURE']
    if len(drivers) != 1:
        raise ValueError('The character take did not import as one armature')
    driver = drivers[0]
    # The model brings its own IK: MMD legs carry a foot IK that moves the knee, and it would
    # fight the take's own solution. The take is the animation, so those solvers are switched off.
    for bone in model.pose.bones:
        for existing in bone.constraints:
            if existing.type == 'IK':
                existing.mute = True
    linked = 0
    for bone in model.pose.bones:
        source = driver.pose.bones.get(bone.name)
        if source is None:
            continue
        constraint = bone.constraints.new('COPY_TRANSFORMS')
        constraint.target = driver
        constraint.subtarget = bone.name
        linked += 1
    for item in driver_objects:
        # The take stays in the project as the editable reference the character follows.
        for old_group in list(item.users_collection):
            old_group.objects.unlink(item)
        group.objects.link(item)
        item.show_in_front = False
    for item in character:
        for old_group in list(item.users_collection):
            old_group.objects.unlink(item)
        group.objects.link(item)
    print('@@CHARACTER', actor['character'].get('name', ''), 'bones', linked, flush=True)
    return model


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
        import_character(actor, first, end, bodies)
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
