"""Key a blendshape head from `face_arkit.json`.

Run Script in the Text Editor opens Blender's file browser: choose the document, and the head is
the first mesh in the scene that has shape keys — importing the character file beside the
document (same name before the first `_`, or the only model in the folder) when the scene has
none. Set *Mesh* in the dialog to name another. The command line runs it without a dialog:

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        --python face_arkit_import.py -- --input face_arkit.json [--object Head] [--report r.json]

A Blender GUI script must not exit: `sys.exit` there closes Blender itself, which reads as a
crash. So the exit code is raised only in background mode, and a refusal is reported in the
dialog (or as a `RuntimeError` on the command line).

The document names the weights the way the export wrote them; a head may spell the sides another
way (`eyeBlinkLeft` rather than `eyeBlink_L`), so shape keys are matched under the same side-aware
key the export uses. A weight the head has no shape key for is reported, not an error.

Frame 1 of Blender is row 0 of the document. The head pose (`pose` in the document) is not a shape
key and is reported rather than applied — rotating a head bone from recorded angles needs the
bone's own axes, which this script cannot know.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy

DOCUMENT = "face_arkit.json"


def key(name: str) -> str:
    flat = "".join(letter for letter in name.lower() if letter not in "_- .")
    for word in ("left", "right"):
        if flat.endswith(word) and len(flat) > len(word):
            return flat[:-len(word)] + "|" + word
    if len(flat) > 1 and flat[-1] in "lr":
        return flat[:-1] + "|" + ("left" if flat[-1] == "l" else "right")
    return flat + "|"


def head_object(name: str):
    if name:
        found = bpy.data.objects.get(name)
        return found if found is not None and found.type == "MESH" else None
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.data.shape_keys is not None:
            return obj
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


def run(path: str, object_name: str = "", report_path: str = "") -> dict:
    """Key the head from `path`; raises RuntimeError with a reason the caller can show."""
    files = take_files(path)
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    names = document.get("names") or []
    rows = document.get("weights") or []
    if not names or not rows:
        raise RuntimeError("%s has no weights" % path)

    head = head_object(object_name)
    imported = ""
    if head is None:
        # One pick is meant to be enough: the character file of the same take comes with it.
        model = model_sibling(path)
        if model is not None:
            import_model(model)
            imported = str(model)
            head = head_object(object_name)
    if head is None:
        raise RuntimeError("no mesh with shape keys" + (" named %s" % object_name
                                                        if object_name else "")
                           + "; put the head beside the JSON or import it first")
    blocks = {key(block.name): block for block in head.data.shape_keys.key_blocks}
    scene = bpy.context.scene
    fps = float(document.get("fps") or 30.0)
    scene.render.fps = max(1, int(round(fps)))
    scene.frame_start = 1
    scene.frame_end = len(rows)

    matched, missing, silent = [], [], []
    bindings = {}
    for slot, name in enumerate(names):
        block = blocks.get(key(name))
        if block is None:
            missing.append(name)
            continue
        # A weight the take never lifts would only add keys that say "zero" all the way; the
        # export writes the whole vocabulary, so most undriven names are exactly that.
        if not any(float(row[slot]) != 0.0 for row in rows):
            silent.append(name)
            continue
        matched.append(name)
        bindings[name] = block.name
        for frame, row in enumerate(rows, start=1):
            block.value = float(row[slot])
            block.keyframe_insert("value", frame=frame)

    scene.frame_set(1)
    report = {"schema": "rgbmocap.facearkit.build/1", "object": head.name,
              "source": str(path), "frames": len(rows), "fps": fps,
              "keyed": matched, "missing_shape_keys": missing,
              "left_at_zero": silent, "bindings": bindings,
              "imported_model": imported,
              "take": {name: str(found) for name, found in files.items()},
              "stale_take": stale_take(path, files),
              "pose_channels": document.get("pose") or []}
    if report_path:
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False)
    return report


class FACEFILE_OT_arkit_import(bpy.types.Operator):
    """Choose face_arkit.json and key the head from it"""

    bl_idname = "facefile.arkit_import"
    bl_label = "Import Face ARKit Weights"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})
    object_name: bpy.props.StringProperty(name="Mesh", description="the head mesh, if not the "
                                                                    "first one with shape keys")
    report_path: bpy.props.StringProperty(name="Report")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            report = run(self.filepath, self.object_name, self.report_path)
        except (RuntimeError, OSError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "keyed %d weights over %d frames on %s"
                    % (len(report["keyed"]), report["frames"], report["object"]))
        if report["missing_shape_keys"]:
            self.report({"WARNING"}, "%d weights have no shape key on this mesh"
                        % len(report["missing_shape_keys"]))
        if report.get("stale_take"):
            self.report({"WARNING"}, "the take's npz is newer than this export (%s); "
                                     "re-export it" % report["stale_take"])
        print("@@FACEARKIT@@ " + json.dumps({"frames": report["frames"], "fps": report["fps"],
                                             "keyed": len(report["keyed"]),
                                             "missing": len(report["missing_shape_keys"]),
                                             "left_at_zero": len(report["left_at_zero"])},
                                            ensure_ascii=False))
        return {"FINISHED"}


def parse() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Key a head from face_arkit.json")
    # Nothing is `required`: a missing argument in the GUI would end Blender.
    parser.add_argument("--input", default="", help="face_arkit.json")
    parser.add_argument("--object", default="", help="the head mesh")
    parser.add_argument("--report", default="", help="write what was keyed to this JSON")
    return parser.parse_known_args(argv)[0]


def main() -> int:
    options = parse()
    path = options.input
    if not path:
        found = beside_blend(DOCUMENT)
        if found is None:
            print("face_arkit_import: no face_arkit.json beside the .blend; name one with --input")
            return 1
        path = str(found)
    report = run(path, options.object, options.report)
    print("@@FACEARKIT@@ " + json.dumps({"frames": report["frames"], "fps": report["fps"],
                                         "keyed": len(report["keyed"]),
                                         "missing": len(report["missing_shape_keys"]),
                                         "left_at_zero": len(report["left_at_zero"])},
                                        ensure_ascii=False))
    return 0


def launch() -> None:
    """A dialog in the GUI; the arguments in the background or when they were given."""
    if bpy.app.background or "--" in sys.argv:
        result = main()
        if bpy.app.background:
            raise SystemExit(result)
        return
    try:
        bpy.utils.unregister_class(FACEFILE_OT_arkit_import)
    except RuntimeError:
        pass
    bpy.utils.register_class(FACEFILE_OT_arkit_import)
    bpy.ops.facefile.arkit_import("INVOKE_DEFAULT")


if __name__ == "__main__":
    launch()
