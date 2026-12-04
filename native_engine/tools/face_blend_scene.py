"""Build a `.blend` of a blendshape head with the project's expression animation keyed on it.

Run inside Blender by the `face_blend` stage, never by hand:

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        --python face_blend_scene.py -- --source head.vrm --arkit face_arkit.json \
        --points face_points.json --rig face_rig.json --scale 0.063 --out project.blend

The head is imported from the file the user submitted, its shape keys are keyed from the ARKit
document the project's face stage produced, the driver points and the bone rig the rig document
binds are built on top, and the result is saved as a portable project with the frame range and
frame rate set to the take's.

The importers beside this script do the work (`face_arkit_import.run`, `face_rig_import.build`);
this script only decides the order, because each of them assumes a Blender session that is already
open.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent


def load(name: str):
    """The importer beside this script, as a module (it is installed in the same folder)."""
    path = HERE / (name + ".py")
    if not path.is_file():
        raise SystemExit("face_blend_scene: missing " + name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Build the face Blender project")
    parser.add_argument("--source", required=True, help="the head model: .vrm/.glb/.gltf/.fbx")
    parser.add_argument("--arkit", default="", help="face_arkit.json")
    parser.add_argument("--points", default="", help="face_points.json")
    parser.add_argument("--rig", default="", help="face_rig.json")
    parser.add_argument("--scale", type=float, default=0.063,
                        help="the character's interocular distance in metres")
    parser.add_argument("--stem", default="", help="what to call the project inside the file")
    parser.add_argument("--out", required=True, help="the .blend to write")
    return parser.parse_known_args(argv)[0]


def main() -> int:
    options = parse()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    faces = load("face_arkit_import")
    faces.import_model(options.source)
    head = faces.head_object("")
    if head is None:
        raise SystemExit("face_blend_scene: the head has no shape keys: " + options.source)

    summary = {"source": Path(options.source).name, "object": head.name, "keyed": 0,
               "frames": 0, "bones": 0, "parent": "", "points": 0, "scale": options.scale}
    if options.arkit:
        report = faces.run(options.arkit)
        summary["keyed"] = len(report["keyed"])
        summary["frames"] = report["frames"]
        summary["missing"] = len(report["missing_shape_keys"])
        summary["stale_take"] = report.get("stale_take", "")
    if options.rig and Path(options.rig).is_file():
        rig = load("face_rig_import")
        report = rig.build(options.rig, options.points, options.scale, "", "FaceRig", "")
        summary["bones"] = report["bones"]
        summary["parent"] = report.get("parent", "")
    if options.points and Path(options.points).is_file():
        with open(options.points, "r", encoding="utf-8") as handle:
            summary["points"] = len(json.load(handle).get("points") or [])

    scene.frame_start = 1
    scene.frame_end = max(scene.frame_end, summary["frames"] or scene.frame_end)
    scene.frame_set(1)
    if options.stem:
        scene.name = options.stem
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True)
    summary["blend"] = str(out)
    print("@@FACEBLEND@@ " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
