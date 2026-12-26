"""Key a Rigify Human face rig in the open .blend from an ARKit-52 track.

usage: blender -b character.blend --python rigify_face_apply.py -- \
           [--armature <name>] --arkit <face_arkit.json> \
           [--map <rigify_face_map.json>] [--offset 0] [--save]

The armature must carry a generated Rigify Human face rig (faces.super_face on the
`face` bone: `jaw_master`, `lid.T.L.002`, `brow.T.L.002` present). The mapping table
defaults to `rigify_face_map.json` beside this script; the project copy lives in
models/face/rigify_face_map.json.
"""
import argparse
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rigify_face  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser(prog='rigify_face_apply.py')
    parser.add_argument('--armature', default='')
    parser.add_argument('--arkit', required=True)
    parser.add_argument('--map', default=str(Path(__file__).resolve().parent /
                                             'rigify_face_map.json'))
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args(argv)
    armature = None
    if args.armature:
        armature = bpy.data.objects.get(args.armature)
    else:
        active = bpy.context.view_layer.objects.active
        if active is not None and rigify_face.has_rigify_face(active):
            armature = active
        else:
            armature = next((item for item in bpy.data.objects
                             if rigify_face.has_rigify_face(item)), None)
    if armature is None or not rigify_face.has_rigify_face(armature):
        raise SystemExit('rigify_face_apply: no generated Rigify Human face rig on the '
                         'armature (jaw_master, lid.T.L.002, brow.T.L.002)')
    keyed = rigify_face.apply_rigify_face(armature, args.arkit, args.map, args.offset,
                                          log=print)
    print('rigify_face_apply: %d controls keyed on %s' % (keyed, armature.name))
    if args.save:
        bpy.ops.wm.save_mainfile()


main()
