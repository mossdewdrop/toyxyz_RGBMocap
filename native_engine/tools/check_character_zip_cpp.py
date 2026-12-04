"""A character arrives as a folder; a zip is how one file upload carries it.

A PMX points at its textures by a path beside the model, and a page upload is one file. So the
importer accepts a zip, unpacks it next to the upload and imports the model inside — the texture
then resolves the way it did on the author's disk. This builds such a bundle from scratch (a
two-bone skinned triangle whose material names a PNG beside it), uploads it as a zip, and asks
what came out:

  * the unzip went beside the zip file, keeping the archive's folders;
  * the model inside is what got imported, not the zip (`source_file`);
  * the texture was found *through the model's own folder*, which is the whole point;
  * a zip with no model is refused with a reason rather than importing nothing.

usage: check.cmd check_character_zip_cpp.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_path import locate  # noqa: E402

SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"

BUILD = r'''
import json, os
import bpy

room = os.environ["ZIPROOM"]
bpy.ops.wm.read_factory_settings(use_empty=True)

# One triangle, weighted to a two-bone armature, under a material that names a PNG.
mesh = bpy.data.meshes.new("skin")
mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
body = bpy.data.objects.new("Body", mesh)
bpy.context.scene.collection.objects.link(body)

picture = os.path.join(room, "skin.png")
image = bpy.data.images.new("skin", 2, 2)
image.filepath = picture
image.file_format = "PNG"
image.save()

material = bpy.data.materials.new("mat")
material.use_nodes = True
nodes = material.node_tree.nodes
texture = nodes.new("ShaderNodeTexImage")
texture.image = image
principled = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
material.node_tree.links.new(texture.outputs["Color"], principled.inputs["Base Color"])
body.data.materials.append(material)

armature = bpy.data.armatures.new("Arm")
rig = bpy.data.objects.new("Rig", armature)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
hips = armature.edit_bones.new("hips")
hips.head, hips.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 0.2)
head = armature.edit_bones.new("head")
head.head, head.tail, head.parent = (0.0, 0.0, 0.2), (0.0, 0.0, 0.4), hips
bpy.ops.object.mode_set(mode="OBJECT")
body.parent = rig
body.modifiers.new("Armature", "ARMATURE").object = rig
for name in ("hips", "head"):
    body.vertex_groups.new(name=name).add([0, 1, 2], 1.0, "REPLACE")

bpy.ops.export_scene.fbx(filepath=os.path.join(room, "tiny.fbx"), use_selection=False,
                         path_mode="RELATIVE", embed_textures=False)
print("@@ZIPBUILD@@ " + json.dumps({"fbx": os.path.join(room, "tiny.fbx")}))
'''

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def build_character(blender: Path, room: Path) -> Path:
    script = room / "build.py"
    script.write_text(BUILD, encoding="utf-8")
    environment = {**os.environ, "ZIPROOM": str(room)}
    run = subprocess.run([str(blender), "--background", "--factory-startup",
                          "--disable-autoexec", "--python-exit-code", "1",
                          "--python", str(script)],
                         capture_output=True, text=True, env=environment)
    model = room / "tiny.fbx"
    if run.returncode != 0 or not model.is_file():
        fail("could not build the fixture: " + ((run.stdout or "") + (run.stderr or ""))[-200:])
    return model


def main() -> int:
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed")
        return 0
    work = Path(tempfile.mkdtemp(prefix="charzip_"))
    model = build_character(blender, work)
    if FAILED:
        print("FAIL")
        return 1

    # The bundle as a character is published: the model, its texture beside it, and a folder of
    # things that are not the character.
    bundle = work / "download" / "tiny.zip"
    bundle.parent.mkdir(parents=True)
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(model, "tiny.fbx")
        archive.write(work / "skin.png", "skin.png")
        archive.writestr("docs/readme.txt", "shipped with the model\n")

    out = work / "out"
    run = subprocess.run([str(blender), "--background", "--factory-startup",
                          "--disable-autoexec", "--python-exit-code", "1",
                          "--python", str(SCRIPT), "--",
                          "--source", str(bundle), "--out", str(out), "--copy-textures"],
                         capture_output=True, text=True)
    text = (run.stdout or "") + (run.stderr or "")
    if run.returncode != 0 or not (out / "rig.json").is_file():
        fail("the import failed: " + text.strip()[-300:])
        print("FAIL")
        return 1

    unpacked = bundle.parent / "tiny.unpacked"
    kept = all((unpacked / name).is_file()
               for name in ("tiny.fbx", "skin.png", "docs/readme.txt"))
    note(f"unpacked beside the upload, folders kept: {kept} -> {'OK' if kept else 'FAIL'}")
    if not kept: fail("the archive did not unpack beside the upload")

    descriptor = json.loads((out / "rig.json").read_text(encoding="utf-8"))
    named = descriptor.get("source_file") == "tiny.fbx"
    note(f"the model inside was imported, not the zip: {descriptor.get('source_file')} -> "
         f"{'OK' if named else 'FAIL'}")
    if not named: fail("source_file is " + str(descriptor.get("source_file")))

    texture = out / "textures" / "skin.png"
    copied = texture.is_file() and texture.read_bytes() == (work / "skin.png").read_bytes()
    note(f"the texture was found beside the model: {copied} -> {'OK' if copied else 'FAIL'}")
    if not copied: fail("no skin.png in the import's textures")

    bones = descriptor.get("armatures") or []
    rigged = bool(bones) and len(bones[0].get("bones") or []) == 2
    note(f"the rig came through: {len(bones[0].get('bones') or []) if bones else 0} bones -> "
         f"{'OK' if rigged else 'FAIL'}")
    if not rigged: fail("the archive's model imported without its two bones")

    # A zip with no model in it is a mistaken upload, not an empty character.
    empty = work / "download" / "empty.zip"
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("readme.txt", "nothing to import\n")
    refused = subprocess.run([str(blender), "--background", "--factory-startup",
                              "--disable-autoexec", "--python-exit-code", "1",
                              "--python", str(SCRIPT), "--",
                              "--source", str(empty), "--out", str(work / "nothing")],
                             capture_output=True, text=True)
    told = refused.returncode != 0 and "holds no model" in (
        (refused.stdout or "") + (refused.stderr or ""))
    note(f"a zip with no model is refused -> {'OK' if told else 'FAIL'}")
    if not told: fail("a zip with no model was not refused")

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
