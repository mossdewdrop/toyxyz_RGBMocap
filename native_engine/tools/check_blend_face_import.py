"""Does the Blender bundle carry the staged face head, and key its expressions?

The head a user picks in the export dialog travels in the bundle and must come out of the
`.blend` wearing the take: mounted on the body's head bone, following it frame by frame, and
keyed with the face stage's weights under its own blendshape names. A model with a body rig
picked by mistake must be refused, not shipped. Blender builds the fixtures here — a head
(one bone named like a VRM's, a mesh with `jawOpen`/`eyeBlink_L` shape keys) and a whole
body (hips, spine, head; no expression shapes) — so the check needs nothing from models/.

What this checks:

  * the bundle stages `face_head.glb` and the scene builder mounts an Empty named
    "Face head" bone-parented to the body skeleton's Head; the head's own rig is gone;
  * the head mesh rides the bone: one pose in the head bone's frame at every sampled
    frame, within a millimetre and a milliradian — the bone turns with the take, so
    world translation alone is free to swing around the joint;
  * the face track's non-zero columns exist as per-frame shape-key curves on the head mesh,
    and their values are the document's, at consecutive frames;
  * a whole-body model staged as a head fails the bundle, and the failure says so;
  * `rig_import.py` takes the same head as a character (the glTF branch): kind `glb`, and
    the rig record carries the shape-key names the face vocabulary matches against.

Skips, saying so, without Blender or the recorded fixture.

usage: check.cmd check_blend_face_import.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_path import locate  # noqa: E402
from runtime_names import exe  # noqa: E402

FIXTURE = ROOT / "projects" / "_native_sam_test"
EXPORT = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
BUNDLE = ROOT / "native_engine" / "build_gpu" / "Release" / "blend_bundle.exe"
ARKIT = ROOT / "native_engine" / "build_gpu" / "Release" / exe("face_arkit_export")
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"
SCENE_SCRIPT = ROOT / "native_engine" / "tools" / "blend_export_scene.py"
RIG_SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FOLLOW_LIMIT = 1e-3     # mesh-in-bone holds still, metres (and its scale, entry-wise)

# Three frames: a jaw, a blink, both — the columns the head's shape keys can show.
CHANNELS = ["jaw_open", "blink_left"]
CHANNEL_AT = {"jaw_open": 0, "blink_left": 3}
PARAMS = np.zeros((3, 24), np.float32)
PARAMS[0, CHANNEL_AT["jaw_open"]] = 0.8
PARAMS[1, CHANNEL_AT["blink_left"]] = 1.0
PARAMS[2, CHANNEL_AT["jaw_open"]] = 0.8
PARAMS[2, CHANNEL_AT["blink_left"]] = 0.5

FIXTURES = r'''
import bmesh
import bpy
import sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out, which = argv[0], argv[1]


def rigged(name, bones, key_specs):
    """One skinned mesh on a skeleton, shape keys when key_specs asks, out as a GLB."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    armature = bpy.data.armatures.new(name + "Rig")
    arm_obj = bpy.data.objects.new(name + "Rig", armature)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    height = 0.0
    for bone_name, length in bones:
        bone = armature.edit_bones.new(bone_name)
        bone.head = (0.0, 0.0, height)
        bone.tail = (0.0, 0.0, height + length)
        height += length
    bpy.ops.object.mode_set(mode="OBJECT")

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.2)
    mesh = bpy.data.meshes.new(name + "Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = arm_obj
    bpy.context.scene.collection.objects.link(obj)
    vertex_group = obj.vertex_groups.new(name=bones[-1][0])
    vertex_group.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = arm_obj
    if key_specs:
        obj.shape_key_add(name="Basis")
        for key_name, drop in key_specs:
            obj.shape_key_add(name=key_name)
            block = mesh.shape_keys.key_blocks[key_name]
            for number, vertex in enumerate(mesh.vertices):
                block.data[number].co = vertex.co + Vector((0.0, 0.0, -drop))
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB")


if which == "head":
    # The head: one bone under the name a VRM head carries, and the two shapes the track drives.
    rigged("Head", [("J_Bip_C_Head", 0.12)],
           [("jawOpen", 0.05), ("eyeBlink_L", 0.0)])
else:
    # The whole body: hips, spine, head, and a mesh with no expression shapes at all.
    rigged("Body", [("Hips", 0.10), ("Spine", 0.25), ("Head", 0.12)], [])
'''

READER = r'''
import bpy
import json
import sys

path, frames = (sys.argv[sys.argv.index("--") + 1:])[:2]
bpy.ops.wm.open_mainfile(filepath=path)
scene = bpy.context.scene
mount = bpy.data.objects.get("Face head")
armatures = [item for item in bpy.data.objects if item.type == "ARMATURE"]


def action_curves(action):
    curves = getattr(action, "fcurves", None)
    if curves is not None:
        return curves
    collected = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                collected.extend(bag.fcurves)
    return collected


def under_mount(obj):
    while obj is not None:
        if obj == mount:
            return True
        obj = obj.parent
    return False


meshes = [item for item in bpy.data.objects
          if item.type == "MESH" and mount is not None and under_mount(item)]

report = {"mount": None, "armatures": len(armatures), "meshes": [m.name for m in meshes],
          "follow": {}, "keys": {}}
if mount is not None:
    report["mount"] = {"parent": mount.parent.name if mount.parent else None,
                       "parent_type": mount.parent_type,
                       "parent_bone": mount.parent_bone}
arm = armatures[0] if armatures else None


def bone_head_world():
    if arm is None:
        return None
    bone = arm.pose.bones.get("Head")
    if bone is None:
        return None
    return arm.matrix_world @ bone.matrix


for frame in json.loads(frames):
    scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    head = bone_head_world()
    report["follow"][str(frame)] = {
        "bone": [head[i][j] for i in range(3) for j in range(4)]
                if head is not None else None,
        "origins": {m.name: [m.matrix_world[i][j] for i in range(3) for j in range(4)]
                    for m in meshes},
    }

for item in meshes:
    keys = item.data.shape_keys
    if keys is None or not keys.animation_data or not keys.animation_data.action:
        continue
    for curve in action_curves(keys.animation_data.action):
        name = curve.data_path
        if "key_blocks[" in name and name.endswith(".value"):
            key = name.split('["')[1].split('"]')[0]
            points = sorted(curve.keyframe_points, key=lambda point: point.co[0])
            report["keys"].setdefault(item.name, {})[key] = {
                "frames": [point.co[0] for point in points],
                "values": [round(point.co[1], 5) for point in points],
            }

print("FACEHEAD: " + json.dumps(report))
'''

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def build_fixtures(blender: Path, work: Path) -> bool:
    script = work / "fixtures.py"
    script.write_text(FIXTURES, encoding="utf-8")
    built = subprocess.run([str(blender), "--background", "--factory-startup",
                            "--disable-autoexec", "--python-exit-code", "1",
                            "--python", str(script), "--", str(work / "head.glb"), "head"],
                           capture_output=True, text=True)
    if built.returncode != 0 or not (work / "head.glb").is_file():
        fail("the head fixture failed to build: "
             + ((built.stderr or "") + (built.stdout or "")).strip()[-250:])
        return False
    second = subprocess.run([str(blender), "--background", "--factory-startup",
                             "--disable-autoexec", "--python-exit-code", "1",
                             "--python", str(script), "--", str(work / "body.glb"), "body"],
                            capture_output=True, text=True)
    if second.returncode != 0 or not (work / "body.glb").is_file():
        fail("the body fixture failed to build: "
             + ((second.stderr or "") + (second.stdout or "")).strip()[-250:])
        return False
    return True


def main() -> int:
    if not EXPORT.is_file() or not BUNDLE.is_file() or not ARKIT.is_file():
        print("  skipped: export_flow, blend_bundle or face_arkit_export is not built")
        return 0
    if not SCENE_SCRIPT.is_file() or not RIG_SCRIPT.is_file():
        print("  skipped: the engine's Blender scripts are missing")
        return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed; the bundle cannot be built or opened")
        return 0
    person = FIXTURE / "person_001"
    if not MODEL.is_file() or not (person / "flow_camera.npz").is_file() \
            or not (person / "flow_prediction.npz").is_file() \
            or not (person / "flow_world.json").is_file() \
            or not (person / "input.mp4").is_file():
        print(f"  skipped: the recorded take is absent ({FIXTURE})")
        return 0

    work = Path(tempfile.mkdtemp(prefix="blendface_"))
    try:
        # The engine the bundle reads is staged fresh from this tree, so the check
        # does not depend on how recently dist/ was installed.
        engine = work / "engine"
        engine.mkdir()
        shutil.copyfile(SCENE_SCRIPT, engine / "blend_export_scene.py")
        shutil.copyfile(ARKIT, engine / exe("face_arkit_export"))
        # The bundle stages the take's own BVH with the export stage before it
        # opens Blender, so the engine carries that tool as well.
        shutil.copyfile(EXPORT, engine / exe("export_flow"))
        if not build_fixtures(blender, work):
            print("FAIL")
            return 1

        project = work / "project"
        project.mkdir()
        with np.load(person / "flow_camera.npz") as archive:
            height, width = (int(value) for value in archive["image_size_hw"])
        (project / "project.json").write_text(
            json.dumps({"fps": 30.0, "width": width, "height": height}), encoding="utf-8")
        for name in ("flow_prediction.npz", "flow_camera.npz", "flow_world.json",
                     "input.mp4"):
            shutil.copyfile(person / name, project / name)
        np.savez(project / "face_params.npz", values=PARAMS, fps=np.float32(30.0))

        exported = subprocess.run(
            [str(EXPORT), "--model", str(MODEL),
             "--prediction", str(project / "flow_prediction.npz"),
             "--project", str(project), "--out", str(project / "motion.bvh"),
             "--camera", str(project / "flow_camera.npz"),
             "--world", str(project / "flow_world.json"),
             "--animate-camera", "--origin", "1"],
            capture_output=True, text=True)
        if exported.returncode != 0:
            fail("the export failed: " + exported.stderr.strip()[:300])
            print("FAIL")
            return 1
        frames = PARAMS.shape[0]
        sampled = sorted({0, frames // 2, frames - 1})

        bundled = subprocess.run(
            [str(BUNDLE), "--project", str(project), "--out", str(work / "bundle"),
             "--prediction", str(project / "flow_prediction.npz"), "--model", str(MODEL),
             "--engine", str(engine), "--origin", "--blender", str(blender),
             "--stem", "check", "--face-head", str(work / "head.glb")],
            capture_output=True, text=True)
        if bundled.returncode != 0:
            fail("the bundle failed: " + ((bundled.stderr or "") + (bundled.stdout or ""))
                 .strip()[-300:])
            print("FAIL")
            return 1
        saved = work / "bundle" / "check.blend"
        if not saved.is_file():
            fail(f"no {saved.name} in the bundle")
            print("FAIL")
            return 1
        note(f"bundle: {saved.name}, {saved.stat().st_size} bytes")

        script = work / "reader.py"
        script.write_text(READER, encoding="utf-8")
        opened = subprocess.run([str(blender), "--background", "--factory-startup",
                                 "--disable-autoexec", "--python-exit-code", "1",
                                 "--python", str(script), "--", str(saved),
                                 json.dumps(sampled)],
                                capture_output=True, text=True)
        report = None
        for line in (opened.stdout or "").splitlines():
            if line.startswith("FACEHEAD: "):
                report = json.loads(line[len("FACEHEAD: "):])
        if report is None:
            fail("Blender reported nothing: "
                 + ((opened.stdout or "") + (opened.stderr or ""))[-300:])
            print("FAIL")
            return 1

        mount = report.get("mount")
        mounted = (mount is not None and mount.get("parent_type") == "BONE"
                   and mount.get("parent_bone") == "Head")
        if mounted:
            note(f"mount: bone-parented to {mount.get('parent_bone')} of "
                 f"{mount.get('parent')}")
        else:
            fail(f"the face head is not bone-parented to Head: {mount}")
        if report.get("armatures") != 1:
            fail(f"the head's own rig is still in the project "
                 f"({report.get('armatures')} armatures)")

        follow = report.get("follow") or {}
        meshes = report.get("meshes") or []
        if not meshes:
            fail("no head mesh ended up under the Face head empty")
        else:
            worst = 0.0
            base = follow.get(str(sampled[0])) or {}
            base_bone = base.get("bone")
            if base_bone is None:
                fail("the body skeleton has no Head bone to follow")
            else:
                # Riding the bone means one pose in the bone's own frame: the head bone
                # turns with the take, so the mesh's world translation is free to swing
                # around the joint — what must hold still is the whole mesh-in-bone
                # transform (its rotation block carries the mesh's scale, so the frames
                # are compared entry by entry rather than through a rotation angle).
                base_frame = np.eye(4)
                base_frame[:3, :] = np.asarray(base_bone, dtype=float).reshape(3, 4)
                for name in meshes:
                    first = (base.get("origins") or {}).get(name)
                    if first is None:
                        fail(f"frame {sampled[0]} reported no origin for {name}")
                        continue
                    first_matrix = np.eye(4)
                    first_matrix[:3, :] = np.asarray(first, dtype=float).reshape(3, 4)
                    seat = np.linalg.inv(base_frame) @ first_matrix
                    for frame in sampled[1:]:
                        entry = follow.get(str(frame)) or {}
                        bone = entry.get("bone")
                        later = (entry.get("origins") or {}).get(name)
                        if bone is None or later is None:
                            fail(f"frame {frame} reported the bone or {name}")
                            continue
                        frame_matrix = np.eye(4)
                        frame_matrix[:3, :] = np.asarray(bone, dtype=float).reshape(3, 4)
                        later_matrix = np.eye(4)
                        later_matrix[:3, :] = np.asarray(later, dtype=float).reshape(3, 4)
                        held = np.linalg.inv(frame_matrix) @ later_matrix
                        worst = max(worst, float(np.abs(held[:3, :] - seat[:3, :]).max()))
            if worst > FOLLOW_LIMIT:
                fail(f"the head mesh leaves the head bone's frame: {worst:.5f}")
            else:
                note(f"head rides the bone's frame: worst {worst:.2e}")

        keys = (report.get("keys") or {})
        key_report = keys.get(meshes[0]) if meshes else None
        expected = {"jawOpen": {"frames": [0.0, 1.0, 2.0], "values": [0.8, 0.0, 0.8]},
                    "eyeBlink_L": {"frames": [0.0, 1.0, 2.0], "values": [0.0, 1.0, 0.5]}}
        keyed = key_report is not None
        for name, want in expected.items():
            got = (key_report or {}).get(name)
            if got is None:
                fail(f"no shape-key curve for {name}")
                keyed = False
                continue
            if got.get("frames") != want["frames"] or got.get("values") != want["values"]:
                fail(f"the {name} curve is {got.get('values')} at frames "
                     f"{got.get('frames')}; expected {want['values']} at "
                     f"{want['frames']}")
                keyed = False
        if keyed:
            note("face keys: jawOpen and eyeBlink_L carry the document's values "
                 "at frames 0..2")

        # A whole body staged as a head is refused before the project is built.
        refused = subprocess.run(
            [str(BUNDLE), "--project", str(project), "--out", str(work / "bundle_body"),
             "--prediction", str(project / "flow_prediction.npz"), "--model", str(MODEL),
             "--engine", str(engine), "--origin", "--blender", str(blender),
             "--stem", "body", "--face-head", str(work / "body.glb")],
            capture_output=True, text=True)
        said = "whole-body" in ((refused.stderr or "") + (refused.stdout or ""))
        if refused.returncode == 0:
            fail("a whole-body model was staged as a face head")
        elif not said:
            fail("the whole-body refusal did not say what was wrong: "
                 + ((refused.stderr or "") + (refused.stdout or "")).strip()[-200:])
        else:
            note("a whole-body model is refused, with the reason")

        # The same head works as a character too: the glTF branch of the assembly.
        rig_home = work / "rig"
        imported = subprocess.run([str(blender), "--background", "--factory-startup",
                                   "--disable-autoexec", "--python-exit-code", "1",
                                   "--python", str(RIG_SCRIPT), "--",
                                   "--source", str(work / "head.glb"),
                                   "--out", str(rig_home)],
                                  capture_output=True, text=True)
        descriptor = {}
        rig_file = rig_home / "rig.json"
        if rig_file.is_file():
            descriptor = json.loads(rig_file.read_text(encoding="utf-8"))
        shapes = sorted({name for mesh in descriptor.get("meshes", [])
                         for name in mesh.get("shape_keys", [])})
        glb_ok = (imported.returncode == 0 and descriptor.get("kind") == "glb"
                  and "jawOpen" in shapes and "eyeBlink_L" in shapes)
        if glb_ok:
            note(f"rig_import: kind glb, shape keys {shapes}")
        else:
            fail(f"rig_import did not record the glb head: kind="
                 f"{descriptor.get('kind')} shapes={shapes} "
                 + ((imported.stderr or "") + (imported.stdout or "")).strip()[-200:])

        if FAILED:
            print("FAIL")
            return 1
        print("OK")
        return 0
    finally:
        if os.environ.get("KEEP_ROOM"):
            print(f"  room kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
