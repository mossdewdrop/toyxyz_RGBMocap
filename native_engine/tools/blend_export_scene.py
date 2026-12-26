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
import math
import struct
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))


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


def apply_rigify_face_track(armature, frame_offset, actor):
    """Key a generated Rigify Human face rig from the ARKit track, when the armature has one."""
    if not job.get('face_arkit') or not actor.get('face', True):
        return 0
    path = folder / 'rigify_face_map.json'
    if not path.is_file():
        path = Path(__file__).resolve().parent / 'rigify_face_map.json'
    if not path.is_file():
        return 0
    import rigify_face
    if not rigify_face.has_rigify_face(armature):
        return 0
    return rigify_face.apply_rigify_face(
        armature, folder / job['face_arkit'], path, frame_offset,
        log=lambda message: print(message, flush=True))


def head_bone_of(armature):
    """The armature's head bone: an exact `head`/`頭` name first, otherwise the shortest
    name that contains `head` without being an end/tip helper (`J_Bip_C_Head` for a VRM,
    `head` for the SMPL body rig, `Head` for Mixamo)."""
    candidates = []
    for bone in armature.pose.bones:
        lowered = bone.name.lower()
        if lowered in ('head', '頭') or '頭' in bone.name:
            return bone
        if 'head' in lowered and not any(word in lowered for word in ('top', 'end', 'tip', 'nub')):
            candidates.append(bone)
    if not candidates:
        return None
    return min(candidates, key=lambda bone: (len(bone.name), bone.name))


def purge_gltf_helper():
    """Blender 5.3's glTF importer leaves a hidden bone-shape "Icosphere" in its own
    "glTF_not_exported" collection; drop both, so no deliverable carries the ball."""
    for collection in list(bpy.data.collections):
        if collection.name != 'glTF_not_exported':
            continue
        for item in list(collection.objects):
            bpy.data.objects.remove(item, do_unlink=True)
        bpy.data.collections.remove(collection)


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
        purge_gltf_helper()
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
    # The descriptor (and so the take) may carry a T-levelled arm rest (rig_import's
    # tpose pass), while this file imports the raw model with its authored droop.
    # The bake is `delta @ rest_model` with delta built from the driver's rest, so
    # a per-bone rest mismatch would leak the droop into the render; level the
    # model the same way so both rests agree before any of them is read.
    if suffix in ('.vrm', '.glb', '.gltf'):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import tpose_normalize
        tpose_normalize.normalize_tpose(
            model, [item for item in character if item.type == 'MESH'],
            lambda message: print('@@TPose ' + message, flush=True))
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
    # The take rides the character's own names, but its rest is the descriptor the
    # retarget worked from — and a rest the retarget yawed (a VRM facing the descriptor's
    # +Y, flipped half a turn to face the source) leaves the driver armature a half turn
    # against the model Blender just imported. A rest rotation cannot see that turn — a
    # chain of plain offsets measures the identity whatever way the skeleton faces — so
    # the turn is fitted from the rest positions instead: one rigid A carrying the
    # driver's rest skeleton onto the model's, over the bones the two share (Kabsch).
    # Each frame's world delta is conjugated by it, which puts the driver's motion into
    # the model's frame exactly (max joint error 0.0000 against A·posed_driver on the
    # yawed VRoid take, against 1.9 m unconjugated). Rests that already agree — PMX, FBX
    # — fit to the identity and the bake is untouched, and a model imported at another
    # scale (mmd_tools' 0.08) fits the identity too, because scaling does not rotate.
    source_pts = [(driver.matrix_world @ rest_d[name]).to_translation()
                  for name in names]
    target_pts = [(model.matrix_world @ rest_m[name]).to_translation()
                  for name in names]
    count = float(len(names))
    source_mean = [sum(point[axis] for point in source_pts) / count for axis in range(3)]
    target_mean = [sum(point[axis] for point in target_pts) / count for axis in range(3)]
    cov = [[0.0] * 3 for _ in range(3)]
    for source, target in zip(source_pts, target_pts):
        for row in range(3):
            for column in range(3):
                cov[row][column] += (source[row] - source_mean[row]) * \
                                    (target[column] - target_mean[column])
    import numpy as np
    u, _, vt = np.linalg.svd(np.array(cov))
    turn3 = vt.T @ np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
    turn = Matrix((turn3.tolist())).to_4x4()
    turn.translation = Vector(target_mean) - turn.to_3x3() @ Vector(source_mean)
    turn_inv = None
    if abs(turn.to_quaternion().angle) > 1e-4:
        turn_inv = turn.inverted()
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
            if turn_inv is not None:
                delta = turn @ delta @ turn_inv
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
    if job.get('face_arkit') and actor.get('face', True):
        face_keyed = apply_face_arkit(character, folder / job['face_arkit'], first + start)
    print('@@CHARACTER', info.get('name', ''), 'kind', suffix, 'bones', len(names),
          'keys', keyed, 'face_keys', face_keyed, flush=True)
    return model, face_keyed


HEAD_HINTS = ('Head', 'head', '頭', 'J_Bip_C_Head', 'mixamorig:Head', 'Head_M', 'head_')

# The GNM Head v4 template's head box (metres): the head sits above the neck and the mesh
# also carries a neck/shoulder bust, so the size is matched on this box, not the whole mesh.
GNM_HEAD_CENTRE = (0.0, 0.2836, 0.0388)
GNM_HEAD_HEIGHT = 0.2471
GNM_HEAD_WIDTH = 0.1828


def import_gnm_head(arm, group, start):
    """The GNM Head v4 mesh with its per-frame expression, laid on the body's head.

    The mesh is the frame-0 canonical vertices (template + identity + expression, no head
    pose); a PC2 vertex cache carries the world-space vertices of every frame, placed the
    way the viewport lays the head out: up from hips to head, front from the shoulder line,
    the head size from the body height, shifted right of the head bone by the layout offset.
    """
    info = job.get('gnm_head') or {}
    path = folder / info.get('file', 'gnm_head.npz')
    if not path.is_file():
        return None
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        canonical = data['vertices'].astype(np.float64)
        triangles = data['triangles'].astype(np.int64)
    frames = int(canonical.shape[0])
    if frames <= 0 or canonical.shape[1] == 0 or triangles.size == 0:
        return None
    offset = float(info.get('offset', 1.0))
    head_scale = float(info.get('scale', 1.0))
    if not np.isfinite(head_scale) or head_scale <= 0.0:
        head_scale = 1.0

    def bone(names):
        for wanted in names:
            for candidate in arm.pose.bones:
                if candidate.name.lower() == wanted.lower():
                    return candidate
        return None

    head = bone(HEAD_HINTS) or head_bone_of(arm)
    hips = bone(('Hips', 'Pelvis', '下半身', 'J_Bip_C_Hips', 'mixamorig:Hips'))
    shoulder_l = bone(('LeftArm', 'LeftShoulder', '左腕', '左肩', 'J_Bip_L_Shoulder',
                       'J_Bip_L_UpperArm'))
    shoulder_r = bone(('RightArm', 'RightShoulder', '右腕', '右肩', 'J_Bip_R_Shoulder',
                       'J_Bip_R_UpperArm'))
    hip_l = bone(('LeftUpLeg', '左足', 'J_Bip_L_UpperLeg'))
    hip_r = bone(('RightUpLeg', '右足', 'J_Bip_R_UpperLeg'))
    if head is None:
        raise ValueError('the GNM head needs a head bone on the armature')

    cx, cy, cz = GNM_HEAD_CENTRE
    centre_offset = np.array([cx, cy, cz])
    placed = np.empty((frames, canonical.shape[1], 3), dtype=np.float64)
    body_height = None
    for frame in range(frames):
        scene.frame_set(start + frame)
        bpy.context.view_layer.update()
        matrix = arm.matrix_world
        head_at = matrix @ head.head
        if body_height is None:
            top = max((matrix @ item.head).z for item in arm.pose.bones)
            body_height = max(0.6, top + 0.16)
        head_size = max(0.12, body_height * 0.145)
        up = (head_at - (matrix @ hips.head)) if hips is not None else Vector((0.0, 0.0, 1.0))
        if up.length < 1e-5:
            up = Vector((0.0, 0.0, 1.0))
        up = up.normalized()
        if shoulder_l is not None and shoulder_r is not None:
            across = (matrix @ shoulder_r.head) - (matrix @ shoulder_l.head)
        elif hip_l is not None and hip_r is not None:
            across = (matrix @ hip_r.head) - (matrix @ hip_l.head)
        else:
            across = Vector((1.0, 0.0, 0.0))
        across = across - up * across.dot(up)
        if across.length < 1e-5:
            across = Vector((1.0, 0.0, 0.0))
        across = across.normalized()
        front = up.cross(across).normalized()
        right = up.cross(front).normalized()
        subject_right = -right
        k = (head_size * head_scale) / GNM_HEAD_HEIGHT
        centre = (head_at + up * (0.42 * head_size) +
                  subject_right * (offset * GNM_HEAD_WIDTH * k))
        local = (canonical[frame] - centre_offset) * k
        placed[frame] = (np.array(centre, dtype=np.float64)
                         + np.array(-subject_right, dtype=np.float64)[None, :] * local[:, 0:1]
                         + np.array(up, dtype=np.float64)[None, :] * local[:, 1:2]
                         + np.array(front, dtype=np.float64)[None, :] * local[:, 2:3])

    # The base mesh is frame 0 in world space; the PC2 cache carries every frame's world
    # positions, so the object itself stays at the origin.
    mesh = bpy.data.meshes.new('GNM head')
    mesh.from_pydata(placed[0].tolist(), [], triangles.tolist())
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj = bpy.data.objects.new('GNM head', mesh)
    group.objects.link(obj)
    material = bpy.data.materials.new('GNM head skin')
    material.diffuse_color = (0.78, 0.62, 0.5, 1.0)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = (0.78, 0.62, 0.5, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.6
    mesh.materials.append(material)
    cache = folder / 'gnm_head.pc2'
    with open(cache, 'wb') as handle:
        handle.write(b'POINTCACHE2\0')
        handle.write(struct.pack('<i', 1))
        handle.write(struct.pack('<i', int(canonical.shape[1])))
        handle.write(struct.pack('<f', 0.0))
        handle.write(struct.pack('<f', 1.0))
        handle.write(struct.pack('<i', frames))
        handle.write(placed.astype('<f4').tobytes())
    modifier = obj.modifiers.new('GNM head animation', 'MESH_CACHE')
    modifier.cache_format = 'PC2'
    modifier.filepath = '//gnm_head.pc2'
    modifier.frame_start = float(start)
    modifier.frame_scale = 1.0
    scene['RGBMoCap gnm head'] = ('GNM Head v4: %d frames, %d vertices' %
                                  (frames, canonical.shape[1]))
    return obj
WHOLE_BODY_WORDS = ('hips', 'pelvis', 'spine', 'leg', 'thigh', 'shin', 'foot', 'toe',
                    'shoulder', 'clavicle', 'arm', 'hand', 'chest')


def head_bone_of(arm):
    """The head bone of a rig, by the hints every face rig speaks."""
    if arm is None or arm.type != 'ARMATURE':
        return None
    bones = arm.pose.bones
    for hint in HEAD_HINTS:
        for bone in bones:
            if bone.name == hint:
                return bone
    for hint in HEAD_HINTS:
        for bone in bones:
            if bone.name.startswith(hint):
                return bone
    return None


def import_face_head(arm, group, face_offset, head_bone_hint):
    """The staged blendshape head: imported, keyed, and mounted on the body's head bone.

    The head rides an Empty that is bone-parented to the head, so playback carries it and
    the user can still drag the Empty to fine-tune; the heuristic placement below is only a
    first guess (its forward in particular may need a 180-degree turn). The head's own
    rig — a VRM carries one — is deleted: its bones name the head for the placement and do
    nothing once the mount is placed, and shape keys live on the mesh, not the rig.
    """
    info = job.get('face_head') or {}
    path = folder / info['file']
    suffix = path.suffix.lower()
    if suffix == '.pmx':
        raise ValueError('a PMX is assembled as a character, not staged as a face head')
    before = set(scene.objects)
    if suffix in ('.vrm', '.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=str(path))
        purge_gltf_helper()
    elif suffix == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(path),
                                 automatic_bone_orientation=False, use_prepost_rot=True,
                                 ignore_leaf_bones=True)
    else:
        raise ValueError('Unsupported face head format: ' + suffix)
    head_objects = list(set(scene.objects) - before)
    head_arms = [item for item in head_objects if item.type == 'ARMATURE']
    meshes = [item for item in head_objects if item.type == 'MESH']
    keyed_meshes = [item for item in meshes if item.data.shape_keys]

    # A whole-body model staged as a head gives the project two bodies; the character
    # assembly is where such a model goes. A rig with spine, hips or limb bones says body,
    # and so does a model where most meshes carry no expression shapes at all.
    body_bones = 0
    for skeleton in head_arms:
        for bone in skeleton.data.bones:
            lowered = bone.name.lower()
            if any(word in lowered for word in WHOLE_BODY_WORDS):
                body_bones += 1
    if body_bones > 0 or (meshes and len(keyed_meshes) <= len(meshes) * 0.6):
        for item in head_objects:
            bpy.data.objects.remove(item, do_unlink=True)
        raise ValueError('this face head is a whole-body model; import it as a character '
                         'instead')

    body_head = None
    if head_bone_hint and head_bone_hint in arm.pose.bones:
        body_head = arm.pose.bones[head_bone_hint]
    if body_head is None:
        body_head = head_bone_of(arm)

    # Scale and placement, world space, before the head's own rig is removed.
    bpy.context.view_layer.update()
    head_joint = None
    head_up = None
    head_forward = None
    skeleton = head_arms[0] if head_arms else None
    model_head = head_bone_of(skeleton)
    if model_head is not None and skeleton is not None:
        head_joint = skeleton.matrix_world @ model_head.bone.head_local
        head_up = (skeleton.matrix_world.to_3x3() @
                   (model_head.bone.tail_local - model_head.bone.head_local)).normalized()
    shoulder_positions = []
    for skeleton_bone in (skeleton.pose.bones if skeleton is not None else []):
        lowered = skeleton_bone.name.lower()
        if 'shoulder' in lowered or 'clavicle' in lowered:
            shoulder_positions.append(
                skeleton.matrix_world @ skeleton_bone.bone.head_local)
    if len(shoulder_positions) >= 2 and head_up is not None:
        line = shoulder_positions[0] - shoulder_positions[1]
        head_forward = line.cross(head_up).normalized()
    else:
        # glTF and FBX both land a forward-facing model along Blender's -Y.
        head_forward = Vector((0.0, -1.0, 0.0))

    body_up = ((arm.matrix_world.to_3x3() @
                (body_head.bone.tail_local - body_head.bone.head_local)).normalized()
               if body_head is not None else Vector((0.0, 0.0, 1.0)))
    body_joint = (arm.matrix_world @ body_head.bone.head_local
                  if body_head is not None else Vector((0.0, 0.0, 0.0)))
    body_forward = None
    body_shoulders = []
    for bone in arm.pose.bones:
        lowered = bone.name.lower()
        if 'shoulder' in lowered or 'clavicle' in lowered:
            body_shoulders.append(arm.matrix_world @ bone.bone.head_local)
    if len(body_shoulders) >= 2 and body_up.length > 1e-6:
        line = body_shoulders[0] - body_shoulders[1]
        candidate = line.cross(body_up)
        if candidate.length > 1e-6:
            body_forward = candidate.normalized()
    if body_forward is None:
        body_forward = Vector((0.0, 1.0, 0.0))

    scale = 1.0
    if model_head is not None and body_head is not None:
        body_length = (body_head.bone.head_local - body_head.bone.tail_local).length
        model_length = (model_head.bone.head_local - model_head.bone.tail_local).length
        if model_length > 1e-9 and body_length > 1e-9:
            scale = body_length / model_length
    elif keyed_meshes:
        # No head bone to measure: the keyed meshes' height stands in for the head size.
        low = Vector((float('inf'),) * 3)
        high = Vector((float('-inf'),) * 3)
        for item in keyed_meshes:
            for corner in item.bound_box:
                world = item.matrix_world @ Vector(corner)
                low = Vector(map(min, low, world))
                high = Vector(map(max, high, world))
        height = max(high.z - low.z, 1e-6)
        scale = ((body_head.bone.head_local - body_head.bone.tail_local).length
                 if body_head is not None else 0.12) / height

    # The mount: the head's own frame (forward, up) is carried onto the body's, and the
    # head joint onto the body's. With no joints measured, the centre of the keyed meshes
    # sits on the head bone's midpoint.
    def frame_basis(up, forward):
        back = -forward
        right = back.cross(up)
        if right.length < 1e-6:
            return None
        right.normalize()
        return Matrix((right, back, up)).transposed().to_4x4()

    if head_up is None or head_up.length < 1e-6:
        head_up = Vector((0.0, 0.0, 1.0))
    head_basis = frame_basis(head_up, head_forward)
    body_basis = frame_basis(body_up, body_forward)
    if head_basis is not None and body_basis is not None:
        rotation = body_basis @ head_basis.inverted()
    else:
        rotation = body_forward.to_track_quat('-Y', 'Z').to_matrix().to_4x4()
    if head_joint is not None:
        placement = (Matrix.Translation(body_joint) @ rotation @ Matrix.Scale(scale, 4) @
                     Matrix.Translation(-head_joint))
    else:
        centre = Vector((0.0, 0.0, 0.0))
        for item in keyed_meshes:
            centre += item.matrix_world.translation
        centre /= max(len(keyed_meshes), 1)
        seat = body_joint + body_up * 0.05
        placement = (Matrix.Translation(seat) @ rotation @ Matrix.Scale(scale, 4) @
                     Matrix.Translation(-centre))

    # Removing an object invalidates every Python reference to it, so the loops below
    # go by name: the armatures go away here, and everything left is looked up fresh.
    head_names = [item.name for item in head_objects]
    for skeleton in head_arms:
        bpy.data.objects.remove(skeleton, do_unlink=True)
    for item in meshes:
        for modifier in list(item.modifiers):
            if modifier.type == 'ARMATURE':
                item.modifiers.remove(modifier)
    bpy.context.view_layer.update()
    for name in head_names:
        item = scene.objects.get(name)
        if item is not None:
            item.matrix_world = placement @ item.matrix_world
    bpy.context.view_layer.update()

    mount = bpy.data.objects.new('Face head', None)
    mount.empty_display_size = 0.05
    bodies.objects.link(mount)
    if body_head is not None:
        mount.parent = arm
        mount.parent_type = 'BONE'
        mount.parent_bone = body_head.name
        # Bone parenting evaluates the world matrix as
        # arm.matrix_world @ pose @ rest^-1 @ parent_inverse @ basis, so an identity
        # parent inverse leaves `basis` to place the mount for good.
        mount.matrix_parent_inverse = Matrix.Identity(4)
        special = arm.matrix_world @ arm.pose.bones[body_head.name].matrix @ \
            arm.data.bones[body_head.name].matrix_local.inverted()
        mount.matrix_basis = special.inverted() @ mount.matrix_world
        bpy.context.view_layer.update()
    for name in head_names:
        item = scene.objects.get(name)
        if item is None:
            continue
        item.parent = mount
        item.matrix_parent_inverse = mount.matrix_world.inverted()
        for old_group in list(item.users_collection):
            old_group.objects.unlink(item)
        group.objects.link(item)
    keyed = 0
    if job.get('face_arkit'):
        keyed = apply_face_arkit(keyed_meshes, folder / job['face_arkit'], face_offset)
    print('@@FACEHEAD', info.get('file', ''), 'meshes', len(meshes), 'face_keys', keyed,
          flush=True)
    return keyed, info.get('file', '')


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
character_face = 0
head_face = 0
rigify_face_keyed = 0
head_name = ''
primary_arm = None
for index, actor in enumerate(actors):
    progress(index, len(actors), 'Building animated body: ' + actor['name'])
    first = int(actor.get('first', 0))
    end = int(actor.get('end', job['frames']))
    if actor.get('character'):
        model, face_keyed = import_character(actor, first, end, bodies)
        if primary_arm is None:
            primary_arm = model
        if face_keyed > 0:
            character_face += face_keyed
        rigify_face_keyed += apply_rigify_face_track(model, first + start, actor)
        if job.get('face_head'):
            head_keyed, head_file = import_face_head(
                model, bodies, first + start, actor.get('head_bone'))
            head_face += head_keyed
            head_name = head_file or head_name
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
    if primary_arm is None:
        primary_arm = arm
    rigify_face_keyed += apply_rigify_face_track(arm, first + start, actor)
    for item in imported:
        move(item, rigs)
        item.show_in_front = False
        if shared and (first != 0 or end != job['frames']):
            visibility(item, first + start, end + start)
    if not shared:
        arm.show_in_front = True
        arm.data.display_type = 'OCTAHEDRAL'
    if job.get('face_head'):
        head_keyed, head_file = import_face_head(
            arm, bodies, first + start, actor.get('head_bone'))
        head_face += head_keyed
        head_name = head_file or head_name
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

if job.get('gnm_head') and primary_arm is not None:
    progress(0, 0, 'Building the GNM head')
    import_gnm_head(primary_arm, bodies, start)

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
rigify_rig = None
if job.get('rigify_rig'):
    progress(0, 0, 'Building the Rigify skeleton')
    import rigify_face as rigify_face_module
    rigify_rig = rigify_face_module.build_rigify_human('Rigify', 'Rigify')
    if rigify_rig is not None:
        scene.frame_set(start)
        bpy.context.view_layer.update()
        # Put the rig's head joint on the first actor's head, turned toward the camera,
        # scaled to the character's own height so the control layout sits on the face.
        target = None
        if primary_arm is not None:
            head_bone = head_bone_of(primary_arm)
            if head_bone is not None:
                target = primary_arm.matrix_world @ head_bone.head
        source_bone = rigify_rig.data.bones.get('ORG-spine.006')
        if target is not None and source_bone is not None:
            head_local = source_bone.head_local.copy()
            scale = 1.0
            if primary_arm is not None:
                character_low = min((primary_arm.matrix_world @ bone.head).z
                                    for bone in primary_arm.pose.bones)
                rig_low = min(bone.head_local.z for bone in rigify_rig.data.bones)
                rig_height = head_local.z - rig_low
                character_height = target.z - character_low
                if rig_height > 1e-3 and character_height > 1e-3:
                    scale = max(0.25, min(2.0, character_height / rig_height))
            yaw = 0.0
            camera_obj = scene.camera
            if camera_obj is not None:
                camera_at = camera_obj.matrix_world.translation
                dx = camera_at.x - target.x
                dy = camera_at.y - target.y
                if dx * dx + dy * dy > 1e-6:
                    yaw = math.atan2(dx, -dy)
            rigify_rig.rotation_mode = 'XYZ'
            rigify_rig.rotation_euler = (0.0, 0.0, yaw)
            rigify_rig.scale = (scale, scale, scale)
            rigify_rig.location = target - (Matrix.Rotation(yaw, 3, 'Z') @ (head_local * scale))
            print('@@RIGIFY placement target=(%.3f, %.3f, %.3f) scale=%.3f yaw=%.1f' % (
                target.x, target.y, target.z, scale, math.degrees(yaw)), flush=True)
        if job.get('face_arkit'):
            map_path = folder / 'rigify_face_map.json'
            if not map_path.is_file():
                map_path = Path(__file__).resolve().parent / 'rigify_face_map.json'
            if map_path.is_file():
                rigify_face_keyed += rigify_face_module.apply_rigify_face(
                    rigify_rig, folder / job['face_arkit'], map_path, start,
                    log=lambda message: print(message, flush=True))
        scene['RGBMoCap rigify'] = ('Rigify Human: %d bones, %d face controls keyed' %
                                    (len(rigify_rig.data.bones), rigify_face_keyed))
        print('@@RIGIFY rig=%s bones=%d controls=%d' % (
            rigify_rig.name, len(rigify_rig.data.bones), rigify_face_keyed), flush=True)

if character_face or head_face or rigify_face_keyed:
    parts = []
    if character_face:
        parts.append(f'character {character_face} channels')
    if head_face:
        parts.append(f'face head {head_name} {head_face} channels')
    if rigify_face_keyed:
        parts.append(f'Rigify face {rigify_face_keyed} controls')
    scene['RGBMoCap face'] = 'ARKit face keyed: ' + ', '.join(parts)
elif job.get('face_arkit'):
    scene['RGBMoCap face'] = 'ARKit face track present; no shape keys matched'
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
