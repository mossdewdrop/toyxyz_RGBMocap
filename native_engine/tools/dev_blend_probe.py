"""Inspect a built Blender bundle: objects, skinning, camera framing, and how far
the deformed body is from the exact surface. Developer probe, not shipped."""
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

folder = Path(sys.argv[sys.argv.index('--') + 1])
blends = list(folder.glob('*.blend'))
if len(blends) != 1:
    raise SystemExit('expected one .blend')
bpy.ops.wm.open_mainfile(filepath=str(blends[0]))
scene = bpy.context.scene
print('BLEND', blends[0].name)
print('BLEND frames', scene.frame_start, scene.frame_end, 'fps', scene.render.fps,
      scene.render.fps_base)
print('BLEND camera', scene.camera.name if scene.camera else None)

kinds = {}
for obj in scene.objects:
    kinds.setdefault(obj.type, []).append(obj.name)
for kind, names in sorted(kinds.items()):
    print('BLEND object', kind, len(names), sorted(names)[:6])

for obj in scene.objects:
    if obj.type != 'MESH':
        continue
    modifiers = [(modifier.type, modifier.object.name if getattr(modifier, 'object', None)
                  else None) for modifier in obj.modifiers]
    print('BLEND mesh modifiers', obj.name, modifiers,
          'groups', len(obj.vertex_groups), 'parent', obj.parent.name if obj.parent else None)

depsgraph = bpy.context.evaluated_depsgraph_get()


def mesh_points(name, frame):
    scene.frame_set(frame)
    depsgraph.update()
    obj = scene.objects[name]
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    points = [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
    evaluated.to_mesh_clear()
    return points


def bone_points(name, frame):
    scene.frame_set(frame)
    depsgraph.update()
    arm = scene.objects[name]
    return {bone.name: arm.matrix_world @ bone.head for bone in
            arm.pose.bones} if arm.pose else {}


for name in [obj.name for obj in scene.objects if obj.type == 'MESH']:
    head = mesh_points(name, 1)
    later = mesh_points(name, 40)
    drift = max((a - b).length for a, b in zip(head, later))
    print('BLEND mesh', name, len(head), 'max move 1->40', round(drift, 4),
          'bbox', [round(min(p[i] for p in head), 3) for i in range(3)],
          [round(max(p[i] for p in head), 3) for i in range(3)])

# Does the surface sit on the skeleton? Match every body to the skeleton it is
# closest to, then report how far apart they are, bone by bone.
from bpy_extras.object_utils import world_to_camera_view

bodies = [obj.name for obj in scene.objects if obj.type == 'MESH']
skeletons = [obj.name for obj in scene.objects if obj.type == 'ARMATURE']
for name in bodies:
    mesh = mesh_points(name, 1)
    best = None
    for arm in skeletons:
        points = bone_points(arm, 1)
        sample = mesh[::5]
        mean = sum(min((point - vertex).length for vertex in sample)
                   for point in points.values()) / max(1, len(points))
        if best is None or mean < best[0]:
            best = (mean, arm)
    if best is None:
        continue
    arm = best[1]
    for frame in (1, 100, 250, 400):
        current = mesh_points(name, frame)[::5]
        points = bone_points(arm, frame)
        mean = sum(min((point - vertex).length for vertex in current)
                   for point in points.values()) / max(1, len(points))
        print('BLEND fit', name, '->', arm, 'frame', frame,
              'mean bone-to-surface', round(mean, 4))
    points = bone_points(arm, 1)
    pelvis = points.get('Hips') or points.get(next(iter(points)))
    corner = world_to_camera_view(scene, scene.camera, pelvis)
    inside = sum(1 for vertex in mesh[::11]
                 if (lambda p: 0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0)(
                     world_to_camera_view(scene, scene.camera, vertex)))
    print('BLEND frame', name, 'pelvis in view', [round(v, 3) for v in corner],
          'vertices in frame', str(inside) + '/' + str(len(mesh[::11])))
    dense = mesh_points(name, 1)
    print('BLEND bounds mesh', name,
          [round(min(p[i] for p in dense), 3) for i in range(3)],
          [round(max(p[i] for p in dense), 3) for i in range(3)])
    print('BLEND bounds bones', arm,
          [round(min(p[i] for p in points.values()), 3) for i in range(3)],
          [round(max(p[i] for p in points.values()), 3) for i in range(3)])
    for bone in ('Hips', 'Head', 'LeftFoot', 'RightFoot', 'LeftHand', 'RightHand',
                 'Spine', 'LeftUpLeg'):
        if bone not in points:
            continue
        distance = min((points[bone] - vertex).length for vertex in dense)
        print('BLEND bone', arm, bone, [round(v, 3) for v in points[bone]],
              'nearest surface', round(distance, 3))

# Optional third argument: the exact SMPL surface export_mesh wrote for one actor,
# compared against what the armature actually deforms the skinned mesh into.
if len(sys.argv) > sys.argv.index('--') + 2:
    exact_path = Path(sys.argv[sys.argv.index('--') + 2])
    # A project with a prepended T-pose puts motion frame 0 on scene frame 1.
    offset = int(sys.argv[sys.argv.index('--') + 3]) if len(sys.argv) > sys.argv.index('--') + 3 else 0
    exact = np.fromfile(exact_path, dtype='<f4')
    for name in bodies:
        vertex_count = len(scene.objects[name].data.vertices)
        if vertex_count == 0 or exact.size % (vertex_count * 3) != 0:
            continue
        total = exact.size // (vertex_count * 3)
        blocks = exact.reshape(total, vertex_count, 3)
        for frame in (1, total // 4, total // 2, total - 2):
            motion = frame - offset
            if not 0 <= motion < total:
                continue
            scene.frame_set(frame)
            depsgraph.update()
            obj = scene.objects[name]
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            points = [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
            evaluated.to_mesh_clear()
            block = blocks[motion]
            mean = 0.0
            worst = 0.0
            for index in range(0, vertex_count, 7):
                point = points[index]
                # Back to the model's Y-up basis: (x, z, -y).
                dx = point.x - float(block[index][0])
                dy = point.z - float(block[index][1])
                dz = -point.y - float(block[index][2])
                distance = (dx * dx + dy * dy + dz * dz) ** 0.5
                mean += distance
                worst = max(worst, distance)
            mean /= max(1, len(range(0, vertex_count, 7)))
            print('BLEND exact', name, 'frame', frame, 'motion frame', motion,
                  'mean deviation', round(mean, 5), 'max', round(worst, 5))
