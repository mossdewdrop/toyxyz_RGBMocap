"""Build the bones a face-rig document binds, each driven by its control point.

Run Script opens Blender's file browser and one pick is enough: choosing `face_rig.json` imports
the character file beside it when the scene has none, builds the driver points from
`face_points.json` when they are missing, and then puts a bone on each empty with one constraint
per bone. The command line does the same with arguments:

    blender -b --factory-startup \
        --python face_points_import.py --python face_rig_import.py -- \
        --points face_points.json --rig face_rig.json --scale 0.063 [--head Head] [--report r.json]

A `translate` bone copies its empty's location, so a moved point moves the bone; a `track` bone
(jaw, eyes) aims at its empty, which is how a hinge with a pivot is driven by one target. The
bones hang under the head joint when one is named (or when the armature has an obvious head), so
the whole rig travels with the head instead of staying in the scene's origin.

The rig is a property of the *model*: `face_rig.json` says where each bone sits in interocular
distances and how it is driven. The take supplies the empties and their animation.

A GUI script must not exit: `sys.exit` there closes Blender, which reads as a crash. A refusal is
reported in the dialog, and only a background run carries an exit code.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

import bpy
from mathutils import Vector

DOCUMENT = "face_rig.json"
POINTS = "face_points.json"
HEAD_HINTS = ("Head", "head", "頭", "J_Bip_C_Head", "mixamorig:Head", "Head_M", "head_")


def script_folder():
    """Where this script lives, so the points importer beside it can be run without a second pick.

    A Text Editor run has no `__file__`, but the text block it came from does.
    """
    try:
        return Path(bpy.context.space_data.text.filepath).parent
    except (AttributeError, TypeError):
        return None


HERE = script_folder()


def script_here():
    """This script's folder: the Text Editor path when there is one, the file path otherwise."""
    if HERE is not None:
        return HERE
    if "__file__" in globals():
        return Path(__file__).parent
    return None


def beside(name: str, given: str):
    if given:
        candidate = Path(bpy.path.abspath(given))
        return candidate if candidate.is_file() else None
    if bpy.data.filepath:
        candidate = Path(bpy.data.filepath).parent / name
        if candidate.is_file():
            return candidate
    return None


def head_parent(name: str):
    if not name:
        return None
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE" and name in obj.data.bones:
            return obj, obj.data.bones[name]
    return None


def guess_head():
    """The head bone, for the path where naming one would be a chore."""
    for obj in bpy.context.scene.objects:
        if obj.type != "ARMATURE":
            continue
        for bone in obj.data.bones:
            if bone.name in HEAD_HINTS:
                return obj, bone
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


def build(rig_source: str, points_source: str = "", scale: float = 1.0, head: str = "",
          collection_name: str = "FaceRig", report_path: str = "") -> dict:
    """Put a bone on each point; raises RuntimeError with a reason the caller can show."""
    files = take_files(rig_source)
    with open(rig_source, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("schema") != "rgbmocap.facerig/1":
        raise RuntimeError("unexpected schema " + str(document.get("schema")))
    bindings = document["bones"]

    points = set()
    points_path = Path(points_source) if points_source else files.get("points")
    if points_path is not None and points_path.is_file():
        with open(points_path, "r", encoding="utf-8") as handle:
            points = {point["name"] for point in json.load(handle)["points"]}

    # The empties the points importer made; the bone sits exactly where its own point is.
    imported = ""
    auto_points = False
    if not any(obj.type == "ARMATURE" for obj in bpy.context.scene.objects):
        # One pick is meant to be enough: the character file of the same take comes with it.
        model = model_sibling(rig_source)
        if model is not None:
            import_model(model)
            imported = str(model)

    bpy.context.view_layer.update()
    missing = [binding["point"] for binding in bindings
               if bpy.data.objects.get(binding["point"]) is None]
    if missing and points_path is not None and points_path.is_file() and script_here() is not None:
        # The empties are the other half of the same take, so build them here rather than making
        # the user run a second script and choose the same folder again.
        points_script = script_here() / "face_points_import.py"
        if points_script.is_file():
            module = runpy.run_path(str(points_script))
            module["build"](str(points_path), scale, head, "FacePoints", "0,0,0", "")
            auto_points = True
            bpy.context.view_layer.update()
            missing = [binding["point"] for binding in bindings
                       if bpy.data.objects.get(binding["point"]) is None]
    if missing:
        raise RuntimeError("no empties for " + ", ".join(missing[:4])
                           + "; put face_points.json beside the rig file")

    existing = bpy.data.objects.get("FaceRig")
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    armature = bpy.data.armatures.new("FaceRig")
    rig = bpy.data.objects.new("FaceRig", armature)
    collection = bpy.data.collections.get(collection_name)
    if collection is None:
        collection = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(collection)
    collection.objects.link(rig)

    parent = head_parent(head)
    if parent is None and not head:
        parent = guess_head()
        if parent is not None:
            print("face_rig_import: rig hangs from bone %s (name a bone to choose)"
                  % parent[1].name)
    if parent is not None:
        parent_armature, parent_bone = parent
        rig.parent = parent_armature
        rig.parent_type = "BONE"
        rig.parent_bone = parent_bone.name
        rig.location = [0.0, 0.0, 0.0]

    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    length = max(0.005, 0.02 * (scale or 1.0))
    for binding in bindings:
        # The rest place comes from the document, not from the empty: an empty is keyed, and
        # reading it would put the bone where the take happens to be at build time — an aimed
        # bone would then sit on its own target and never have anything to aim at.
        bone_head = Vector([axis * (scale or 1.0) for axis in binding["at"]])
        bone = armature.edit_bones.new(binding["name"])
        bone.head = bone_head
        # A translate bone points along its face-frame x axis, a track bone along its aim;
        # the tail is only visible geometry, the constraint does the work.
        bone.tail = bone_head + Vector((length, 0.0, 0.0)) if binding["drive"] == "translate" \
            else bone_head + Vector((0.0, length, 0.0))
        bone.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")

    made = 0
    tracking = 0
    for binding in bindings:
        posed = rig.pose.bones.get(binding["name"])
        empty = bpy.data.objects[binding["point"]]
        if binding["drive"] == "track":
            constraint = posed.constraints.new("DAMPED_TRACK")
            constraint.track_axis = "TRACK_Y"
            tracking += 1
        else:
            constraint = posed.constraints.new("COPY_LOCATION")
            # World space on both sides: the bone's head lands on the point, wherever the head
            # joint currently is, without the rig's own parent adding an offset twice.
            constraint.use_offset = False
        constraint.target = empty
        constraint.owner_space = "WORLD"
        constraint.target_space = "WORLD"
        constraint.name = binding["drive"]
        made += 1

    report = {"schema": "rgbmocap.facerig.build/1", "bones": len(bindings),
              "constraints": made, "track": tracking,
              "translate": made - tracking, "parent": parent[1].name if parent else "",
              "imported_model": imported, "auto_points": auto_points,
              "take": {name: str(found) for name, found in files.items()},
              "stale_take": stale_take(rig_source, files),
              "points_expected": sorted(points) if points else [b["point"] for b in bindings]}
    if report_path:
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False)
    return report


class FACEFILE_OT_rig_import(bpy.types.Operator):
    """Choose face_rig.json and build the bones it binds"""

    bl_idname = "facefile.rig_import"
    bl_label = "Import Face Rig Bones"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})
    points: bpy.props.StringProperty(name="Points", description="face_points.json, when not beside it")
    scale: bpy.props.FloatProperty(name="Interocular (m)", default=1.0, min=0.0001,
                                   description="the character's interocular distance in metres")
    head: bpy.props.StringProperty(name="Head bone", description="armature bone the rig hangs from")
    collection: bpy.props.StringProperty(name="Collection", default="FaceRig")
    report_path: bpy.props.StringProperty(name="Report")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            report = build(self.filepath, self.points, self.scale, self.head, self.collection,
                           self.report_path)
        except (RuntimeError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "%d bones, %d constraints (parent %s, points %s)"
                    % (report["bones"], report["constraints"], report["parent"] or "none",
                       "found" if report.get("take", {}).get("points") else "none"))
        if report.get("stale_take"):
            self.report({"WARNING"}, "the take's npz is newer than this export (%s); "
                                     "re-export it" % report["stale_take"])
        print("@@FACERIG@@ " + json.dumps(report, ensure_ascii=False))
        return {"FINISHED"}


def parse() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Build the face rig bones")
    # Nothing is `required`: in the GUI a missing argument would end Blender.
    parser.add_argument("--rig", default="", help="face_rig.json (default: beside the .blend)")
    parser.add_argument("--points", default="", help="face_points.json, to report the points")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="the character's interocular distance in metres")
    parser.add_argument("--head", default="", help="armature bone the rig hangs from")
    parser.add_argument("--collection", default="FaceRig")
    parser.add_argument("--report", default="", help="write what was made to this JSON")
    return parser.parse_known_args(argv)[0]


def main() -> int:
    options = parse()
    rig_path = beside(DOCUMENT, options.rig)
    if rig_path is None:
        print("face_rig_import: no face_rig.json beside the .blend; name one with --rig")
        return 1
    report = build(str(rig_path), options.points, options.scale, options.head,
                   options.collection, options.report)
    print("@@FACERIG@@ " + json.dumps(report, ensure_ascii=False))
    return 0


def launch() -> None:
    """A dialog in the GUI; the arguments in the background or when they were given."""
    if bpy.app.background or "--" in sys.argv:
        result = main()
        if bpy.app.background:
            raise SystemExit(result)
        return
    try:
        bpy.utils.unregister_class(FACEFILE_OT_rig_import)
    except RuntimeError:
        pass
    bpy.utils.register_class(FACEFILE_OT_rig_import)
    bpy.ops.facefile.rig_import("INVOKE_DEFAULT")


if __name__ == "__main__":
    launch()
