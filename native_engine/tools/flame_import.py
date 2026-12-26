"""Build the native FLAME head mesh into Blender as an animated head.

Run inside Blender by the `face_blend` stage (via `face_blend_scene.py`), or by hand:

    blender -b --factory-startup --python-exit-code 1 --python flame_import.py -- \
        --mesh flame.npz --scale 0.063 --out flame.blend

`flame.npz` is the `flame_forward` output: `vertices` `(frames, V, 3)` f32, `faces`
`(T, 3)` i64, `landmarks` `(frames, L, 3)` f32. The head is built from frame 0 and the
remaining frames become one **shape key per frame**, keyed with CONSTANT interpolation so
each frame shows exactly that frame's mesh and nothing is invented between samples.

FLAME vertices are Y-up; Blender is Z-up, so the mesh is turned a quarter turn about X
(`(x, y, z) -> (x, -z, y)`). The head is then centred on its bounding box and scaled so its
height is a standard ~3.6 interocular distances (`--scale` is the character's interocular
distance in metres, the same number the other face importers take), so it arrives at the
origin at a sane size. World placement on a body take's head bone is a later pass.

A GUI script must not exit: `sys.exit` there closes Blender. A refusal is reported in the
dialog, and only a background run carries an exit code.
"""
import argparse
import sys

import bpy
import numpy as np

# A head is about 3.6 interocular distances tall (~0.226 m at the 0.063 m default).
HEAD_INTEROCULAR_HEIGHTS = 3.6


def _turn_to_z_up(points: np.ndarray) -> np.ndarray:
    """FLAME is Y-up, Blender Z-up: (x, y, z) -> (x, -z, y)."""
    out = np.empty_like(points)
    out[..., 0] = points[..., 0]
    out[..., 1] = -points[..., 2]
    out[..., 2] = points[..., 1]
    return out


def build(mesh_path: str, scale: float = 0.063, parent: str = "", collection: str = "",
          report_path: str = "") -> dict:
    """Make the head object from `flame.npz` and key it. Returns what was made."""
    if scale <= 0.0:
        raise ValueError("scale must be positive (interocular distance in metres)")
    data = np.load(mesh_path)
    vertices = np.asarray(data["vertices"], dtype=np.float64)   # (F, V, 3)
    faces = np.asarray(data["faces"], dtype=np.int64)           # (T, 3)
    if vertices.ndim != 3 or vertices.shape[2] != 3:
        raise RuntimeError("vertices must be (frames, V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise RuntimeError("faces must be (T, 3)")
    frames, count = int(vertices.shape[0]), int(vertices.shape[1])

    # One common turn/centre/scale for every frame, so the animation is preserved.
    turned = _turn_to_z_up(vertices)
    low = turned.reshape(-1, 3).min(axis=0)
    high = turned.reshape(-1, 3).max(axis=0)
    centre = (low + high) * 0.5
    height = float(high[2] - low[2])
    target = max(1e-4, scale * HEAD_INTEROCULAR_HEIGHTS)
    factor = target / height if height > 1e-6 else 1.0
    shaped = (turned - centre) * factor

    collection_target = None
    if collection:
        collection_target = bpy.data.collections.get(collection)
        if collection_target is None:
            collection_target = bpy.data.collections.new(collection)
            bpy.context.scene.collection.children.link(collection_target)

    mesh = bpy.data.meshes.new("FLAMEHead")
    mesh.from_pydata([tuple(v) for v in shaped[0]], [], [tuple(int(i) for i in f) for f in faces])
    mesh.update()
    head = bpy.data.objects.new("FLAMEHead", mesh)
    if collection_target is not None:
        collection_target.objects.link(head)
    else:
        bpy.context.scene.collection.objects.link(head)

    # Relative shape keys: Basis is frame 0, then one key per later frame. A CONSTANT
    # interpolation holds each frame's mesh until the next key, so the animation is exact.
    head.shape_key_add(name="Basis", from_mix=False)
    head.data.shape_keys.use_relative = True
    keys = [head.data.shape_keys.key_blocks["Basis"]]
    for frame in range(1, frames):
        key = head.shape_key_add(name="frame_%04d" % frame, from_mix=False)
        key.data.foreach_set("co", shaped[frame].reshape(-1))
        keys.append(key)
    head.data.shape_keys.key_blocks["Basis"].data.foreach_set(
        "co", shaped[0].reshape(-1))

    keyed = 0
    if frames > 1:
        # Key k shows on Blender frame k+1. Each key needs an explicit 0 at frame 1: its
        # own keyframes are only 1 (its frame) and 0 (the next), and with no earlier point
        # CONSTANT interpolation would hold that leading 1 backward, so every key would be
        # 1 at frame 1 and their deltas would sum into a blown-up mesh.
        for index in range(1, frames):
            number = index + 1
            keys[index].value = 0.0
            keys[index].keyframe_insert(data_path="value", frame=1)
            keys[index].value = 1.0
            keys[index].keyframe_insert(data_path="value", frame=number)
            keys[index].value = 0.0
            keys[index].keyframe_insert(data_path="value", frame=number + 1)
            keyed += 1
        action = head.data.shape_keys.animation_data.action if \
            head.data.shape_keys.animation_data else None
        if action is not None:
            for curve in getattr(action, "fcurves", []):
                for point in curve.keyframe_points:
                    point.interpolation = "CONSTANT"
            for layer in getattr(action, "layers", []):     # Blender 4.4+ slotted actions
                for strip in getattr(layer, "strips", []):
                    for bag in getattr(strip, "channelbags", []):
                        for curve in bag.fcurves:
                            for point in curve.keyframe_points:
                                point.interpolation = "CONSTANT"

    parent_name = ""
    if parent:
        target = head_bone(parent)
        if target is not None:
            armature, bone = target
            head.parent = armature
            head.matrix_parent_inverse = armature.matrix_world.inverted()
            head.parent_type = "BONE"
            head.parent_bone = bone.name
            parent_name = bone.name

    report = {"object": head.name, "vertices": count, "faces": int(faces.shape[0]),
              "frames": frames, "keyed": keyed, "scale": float(scale),
              "height": height * factor, "parent": parent_name}
    if report_path:
        import json
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    return report


def head_bone(name: str):
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE" and name in obj.data.bones:
            return obj, obj.data.bones[name]
    return None


class FACEFILE_OT_flame_import(bpy.types.Operator):
    """Choose flame.npz and build the animated FLAME head"""

    bl_idname = "facefile.flame_import"
    bl_label = "Import FLAME Head"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.npz", options={"HIDDEN"})
    scale: bpy.props.FloatProperty(name="Interocular (m)", default=0.063, min=0.0001)
    parent: bpy.props.StringProperty(name="Head bone", description="armature bone to parent to")
    collection: bpy.props.StringProperty(name="Collection", default="")
    report_path: bpy.props.StringProperty(name="Report")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            report = build(self.filepath, self.scale, self.parent, self.collection,
                           self.report_path)
        except (RuntimeError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "built %s: %d frames, %d verts"
                    % (report["object"], report["frames"], report["vertices"]))
        print("@@FLAME@@ object=%s vertices=%d faces=%d frames=%d keyed=%d"
              % (report["object"], report["vertices"], report["faces"], report["frames"],
                 report["keyed"]))
        return {"FINISHED"}


def parse() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Build the animated FLAME head")
    parser.add_argument("--mesh", default="", help="flame.npz from flame_forward")
    parser.add_argument("--scale", type=float, default=0.063,
                        help="the character's interocular distance in metres")
    parser.add_argument("--parent", default="", help="armature head bone to parent to")
    parser.add_argument("--collection", default="")
    parser.add_argument("--report", default="", help="write what was made to this JSON")
    parser.add_argument("--out", default="", help="save the .blend here")
    return parser.parse_known_args(argv)[0]


def main() -> int:
    options = parse()
    if not options.mesh:
        print("flame_import: --mesh flame.npz is required")
        return 1
    report = build(bpy.path.abspath(options.mesh), options.scale, options.parent,
                   options.collection, options.report)
    if options.out:
        out = bpy.path.abspath(options.out)
        bpy.ops.wm.save_as_mainfile(filepath=out, copy=True)
    print("@@FLAME@@ object=%s vertices=%d faces=%d frames=%d keyed=%d"
          % (report["object"], report["vertices"], report["faces"], report["frames"],
             report["keyed"]))
    return 0


def launch() -> None:
    if bpy.app.background or "--" in sys.argv:
        result = main()
        if bpy.app.background:
            raise SystemExit(result)
        return
    try:
        bpy.utils.unregister_class(FACEFILE_OT_flame_import)
    except RuntimeError:
        pass
    bpy.utils.register_class(FACEFILE_OT_flame_import)
    bpy.ops.facefile.flame_import("INVOKE_DEFAULT")


if __name__ == "__main__":
    launch()
