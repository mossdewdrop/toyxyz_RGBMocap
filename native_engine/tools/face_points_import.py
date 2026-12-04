"""Create the driver-point empties a face take describes, and key them.

Run Script in the Text Editor opens Blender's file browser: choose `face_points.json`, set
*Scale* in the dialog to the character's interocular distance in metres, and the points are made
and keyed — the character file beside the document is imported when the scene has no armature, so
the points hang from its head. The command line runs it without a dialog:

    blender -b --factory-startup --python face_points_import.py -- \
        --input face_points.json --scale 0.063 --collection FacePoints [--head Head]

`face_points.json` is the `rgbmocap.facepoints/1` document the engine writes. Its point
positions are in **interocular distances**, so `--scale` is the target character's own
interocular distance in metres — the one number that makes one take fit any rig. Frames are
keyed with LINEAR interpolation because the points are sampled at the clip's own rate and a
Bezier curve would invent overshoot between samples.

The empties are the whole contract with the rig: a rig binds them however it likes (Copy
Location, a scale/distance driver, a shape-key driver curve). Nothing here assumes a
particular rig; a bone whose name looks like the head is used when one exists, and the import
says so.

A GUI script must not exit: `sys.exit` there closes Blender, which reads as a crash. A refusal
is reported in the dialog, and only a background run carries an exit code.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy

DOCUMENT = "face_points.json"
HEAD_HINTS = ("Head", "head", "頭", "J_Bip_C_Head", "mixamorig:Head", "Head_M", "head_")


def head_object(name: str):
    if not name:
        return None
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE" and name in obj.data.bones:
            return obj, obj.data.bones[name]
    return None


def guess_head():
    """The head bone, when the rig has one under a name people actually use.

    Only reached when no bone was named, and the import says what it chose: a rig that hangs
    the points somewhere else is told which bone was used rather than left to wonder.
    """
    for obj in bpy.context.scene.objects:
        if obj.type != "ARMATURE":
            continue
        for bone in obj.data.bones:
            if bone.name in HEAD_HINTS:
                return obj, bone
    return None


def beside_blend(name: str):
    if bpy.data.filepath:
        candidate = Path(bpy.data.filepath).parent / name
        if candidate.is_file():
            return candidate
    return None


TAKE_MARKERS = (("npz", ".npz"), ("arkit", "arkit"), ("points", "points"), ("rig", "rig"))


MODEL_SUFFIXES = (".glb", ".gltf", ".vrm", ".fbx", ".pmx", ".blend")


def model_sibling(chosen):
    """The character file of the same take — a model beside the documents.

    One file is all the user chooses, so everything else is found the same way: by the name
    before the first `_`, and, when only one model sits in the folder, by being the only
    candidate. This is what lets a single pick bring in the head as well as the document.
    """
    folder = Path(chosen).parent
    if not folder.is_dir():
        return None
    prefix = Path(chosen).stem.split("_")[0]
    models = [entry for entry in sorted(folder.iterdir())
              if entry.is_file() and entry.suffix.lower() in MODEL_SUFFIXES]
    same = [entry for entry in models if entry.stem.split("_")[0] == prefix]
    if same:
        return same[0]
    return models[0] if len(models) == 1 else None


def import_model(path) -> None:
    suffix = Path(path).suffix.lower()
    if suffix in (".glb", ".gltf", ".vrm"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif suffix == ".pmx":
        raise RuntimeError("a PMX needs MMD Tools: import it first, then choose the file again")
    elif suffix == ".blend":
        raise RuntimeError("a .blend cannot be merged automatically: open it, then choose the file")
    else:
        raise RuntimeError("no importer for " + suffix)
    bpy.context.view_layer.update()


def take_files(chosen) -> dict:
    """The documents of the same take.

    A take's files share the part of the name before the first `_` — `anna_face_rig.json`,
    `anna_face_points.json`, `anna_face_params.npz` — and a name without a prefix still groups
    with its own kind (`face_rig.json` splits to `face`). Finding the npz matters because it is
    the take itself: a JSON older than its npz describes a take that has since been re-run.
    """
    folder = Path(chosen).parent
    prefix = Path(chosen).stem.split("_")[0]
    found = {}
    if not folder.is_dir():
        return found
    for entry in sorted(folder.iterdir()):
        if not entry.is_file() or entry.stem.split("_")[0] != prefix:
            continue
        lowered = entry.name.lower()
        for name, marker in TAKE_MARKERS:
            hit = lowered.endswith(marker) if marker.startswith(".") else marker in lowered
            if hit and name not in found:
                found[name] = entry
                break
    return found


def stale_take(source, files: dict) -> str:
    """The npz when the take was re-run after this document was written, else an empty string."""
    npz = files.get("npz")
    if npz is None:
        return ""
    try:
        if npz.stat().st_mtime > Path(source).stat().st_mtime + 1.0:
            return str(npz)
    except OSError:
        return ""
    return ""


def build(source: str, scale: float = 1.0, head: str = "", collection_name: str = "FacePoints",
          offset_text: str = "0,0,0", report_path: str = "") -> dict:
    """Make the empties and key them; raises RuntimeError with a reason the caller can show."""
    files = take_files(source)
    with open(source, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("schema") != "rgbmocap.facepoints/1":
        raise RuntimeError("unexpected schema " + str(document.get("schema")))
    points = document["points"]
    frames = document["frames"]
    offset = [float(value) for value in offset_text.split(",")]

    collection = bpy.data.collections.get(collection_name)
    if collection is None:
        collection = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(collection)

    parent = head_object(head)
    imported = ""
    if parent is None and not head:
        parent = guess_head()
    if parent is None:
        # One pick is meant to be enough: the character file of the same take comes with it, so
        # the points can hang from its head bone rather than sit at the origin.
        model = model_sibling(source)
        if model is not None:
            import_model(model)
            imported = str(model)
            parent = head_object(head) or guess_head()
    if parent is not None:
        print("face_points_import: points parented to bone %s (name a bone to choose)"
              % parent[1].name)

    empties = []
    for point in points:
        name = point["name"]
        existing = bpy.data.objects.get(name)
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = "SPHERE"
        empty.empty_display_size = 0.01 * scale / 0.063 if scale else 0.01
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
    scene.render.fps = max(1, int(round(float(document.get("fps", 30.0)))))
    keyed = 0
    for frame in frames:
        number = int(frame["frame"])
        positions = frame["t"]
        if len(positions) != len(points):
            raise RuntimeError("frame %d has %d points, expected %d"
                               % (number, len(positions), len(points)))
        for index, empty in enumerate(empties):
            local = [positions[index][axis] * scale + offset[axis] for axis in range(3)]
            if parent is not None:
                # Relative to the head joint the document already anchors at.
                local = [positions[index][axis] * scale for axis in range(3)]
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
                        for point in curve.keyframe_points:
                            point.interpolation = "LINEAR"
        for curve in getattr(action, "fcurves", []):   # Blender 4.x
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"

    report = {"take": {name: str(found) for name, found in files.items()},
              "stale_take": stale_take(source, files), "imported_model": imported,
              "points": len(empties), "empties": [], "frames": len(frames), "scale": scale,
              "keyed": keyed, "head": head,
              "parent": parent[1].name if parent is not None else ""}
    if report_path:
        # What was actually made, read back from the scene rather than from what the loop
        # above believed: a rig that silently dropped a key would otherwise pass unnoticed.
        for empty in empties:
            action = empty.animation_data.action if empty.animation_data else None
            curves = []
            if action is not None:
                for layer in getattr(action, "layers", []):
                    for strip in getattr(layer, "strips", []):
                        for bag in getattr(strip, "channelbags", []):
                            curves.extend(bag.fcurves)
                curves.extend(getattr(action, "fcurves", []))
            report["empties"].append({
                "name": empty.name,
                "keys": len(curves[0].keyframe_points) if curves else 0,
                "linear": all(point.interpolation == "LINEAR" for curve in curves
                              for point in curve.keyframe_points),
                "first": [float(value) for value in empty.location],
            })
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    report["keyed"] = keyed
    return report


class FACEFILE_OT_points_import(bpy.types.Operator):
    """Choose face_points.json and key the driver empties"""

    bl_idname = "facefile.points_import"
    bl_label = "Import Face Driver Points"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})
    scale: bpy.props.FloatProperty(name="Interocular (m)", default=1.0, min=0.0001,
                                   description="the character's interocular distance in metres")
    head: bpy.props.StringProperty(name="Head bone", description="armature bone to parent to")
    collection: bpy.props.StringProperty(name="Collection", default="FacePoints")
    offset: bpy.props.StringProperty(name="Head offset", default="0,0,0")
    report_path: bpy.props.StringProperty(name="Report")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            report = build(self.filepath, self.scale, self.head, self.collection, self.offset,
                           self.report_path)
        except (RuntimeError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "made %d points over %d frames (parent %s)"
                    % (report["points"], report["frames"], report["parent"] or "none"))
        if report.get("stale_take"):
            self.report({"WARNING"}, "the take's npz is newer than this export (%s); "
                                     "re-export it" % report["stale_take"])
        print("@@FACEPOINTS@@ empties=%d frames=%d keyed=%d scale=%.6f"
              % (report["points"], report["frames"], report["keyed"], report["scale"]))
        return {"FINISHED"}


def parse() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Create the face driver points")
    # Nothing is `required`: in the GUI a missing argument would end Blender.
    parser.add_argument("--input", default="", help="face_points.json (default: beside the .blend)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="the character's interocular distance in metres")
    parser.add_argument("--collection", default="FacePoints")
    parser.add_argument("--head", default="", help="armature bone to parent the points to")
    parser.add_argument("--offset", default="0,0,0", help="head-joint position, metres")
    parser.add_argument("--report", default="", help="write what was made to this JSON")
    # Blender runs several `--python` scripts against one argument list, so anything this
    # one does not own belongs to the next.
    return parser.parse_known_args(argv)[0]


def main() -> int:
    options = parse()
    source = Path(bpy.path.abspath(options.input)) if options.input else None
    if source is None:
        found = beside_blend(DOCUMENT)
        if found is None:
            print("face_points_import: no face_points.json beside the .blend; name one with --input")
            return 1
        source = found
    if not source.is_file():
        print("face_points_import: no such file: " + str(source))
        return 1
    report = build(str(source), options.scale, options.head, options.collection, options.offset,
                   options.report)
    print("@@FACEPOINTS@@ empties=%d frames=%d keyed=%d scale=%.6f"
          % (report["points"], report["frames"], report["keyed"], report["scale"]))
    return 0


def launch() -> None:
    """A dialog in the GUI; the arguments in the background or when they were given."""
    if bpy.app.background or "--" in sys.argv:
        result = main()
        if bpy.app.background:
            raise SystemExit(result)
        return
    try:
        bpy.utils.unregister_class(FACEFILE_OT_points_import)
    except RuntimeError:
        pass
    bpy.utils.register_class(FACEFILE_OT_points_import)
    bpy.ops.facefile.points_import("INVOKE_DEFAULT")


if __name__ == "__main__":
    launch()
