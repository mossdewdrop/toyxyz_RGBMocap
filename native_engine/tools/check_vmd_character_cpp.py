"""Does the delivered VMD reproduce the character take it was written from?

Every other VMD check works on a synthetic take. This one runs the product path over HTTP —
upload the PMX, import it through Blender, retarget the recorded take onto it, export the MMD
motion from *that* take — and then reads the file back through `mmd_tools`, which is the only
witness to MMD's own composition.

The assertion is a joint-angle invariant, chosen because it is free of both conventions this
path involves (the take is right-handed Y-up, MMD is left-handed, Blender is Z-up; and
`mmd_tools` renames the standard bones on import):

    |local rotation of a joint in the take| == |local delta the model makes|

A key written as `K = rest^T · D_ancestor^T · D_bone · rest` is a conjugation of the take's
relative rotation, and a conjugation preserves the angle; so if the writer and MMD agree, the
two numbers are equal bone by bone. A key written in the wrong frame, or one that folds an
ancestor's motion into the wrong bone, moves them apart. The comparison is keyed by the PMX
bone name, which `mmd_tools` keeps in `mmd_bone.name_j`.

  * the import, the retarget and the export all succeed (the receipt names the take);
  * at two sampled frames, every mapped body bone's angle agrees within one degree;
  * the pose is finite.

Skips — saying so — without Blender, the PMX, the recorded take or the installed stages.

usage: check.cmd check_vmd_character_cpp.py
"""
from __future__ import annotations

import os
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, fixture  # noqa: E402
from blender_path import locate  # noqa: E402
from runtime_names import exe, link_tree, pick_port  # noqa: E402

PMX_CANDIDATES = (
    EXAMPLE / "mmd" / "杏山カズサ.pmx",
    EXAMPLE / "聖園ミカ_配布_ver1.1" / "聖園ミカ_軽装_ver1.1.pmx",
)
PORT = 8900
TOLERANCE = 1.0        # degrees

APPLY = r'''
import addon_utils, bpy, json, math, sys
pmx, vmd, frames_json = (sys.argv[sys.argv.index("--") + 1:])[:3]
frames = json.loads(frames_json)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable("bl_ext.blender_org.mmd_tools", default_set=True, persistent=True)
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, clean_model=True,
                               types={"ARMATURE"}, log_level="ERROR")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
rest_local = {}
mmd_name = {}
for bone in arm.data.bones:
    own = bone.matrix_local.to_quaternion()
    parent = bone.parent
    rest_local[bone.name] = (parent.matrix_local.to_quaternion().inverted() @ own
                             if parent else own)
    name = getattr(getattr(bone, "mmd_bone", None), "name_j", "") or bone.name
    mmd_name[bone.name] = name
bpy.context.view_layer.objects.active = arm
for other in bpy.context.selected_objects:
    other.select_set(False)
arm.select_set(True)
bpy.ops.mmd_tools.import_vmd(filepath=vmd, scale=0.08, bone_mapper="PMX",
                             update_scene_settings=False)

report = {}
for frame in frames:
    # VMD frame N lands on Blender frame N+1.
    bpy.context.scene.frame_set(int(frame) + 1)
    bpy.context.view_layer.update()
    angles = {}
    finite = True
    for bone in arm.data.bones:
        posed = arm.pose.bones.get(bone.name)
        if posed is None or bone.name not in rest_local:
            continue
        own = posed.matrix.to_quaternion()
        parent = bone.parent
        local = (own if parent is None
                 else arm.pose.bones[parent.name].matrix.to_quaternion().inverted() @ own)
        if not all(math.isfinite(v) for v in local):
            finite = False
            continue
        delta = local.rotation_difference(rest_local[bone.name]).angle
        delta = min(delta, 2.0 * math.pi - delta)
        angles[mmd_name[bone.name]] = round(math.degrees(delta), 3)
    report[str(frame)] = {"finite": finite, "angles": angles}
print("MEASURE: " + json.dumps(report, ensure_ascii=False))
'''


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    # A character id is the model's own name and on an MMD model that is Japanese.
    path = urllib.parse.quote(path, safe="/?=&")
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=900) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        body = failure.read()
        try:
            return failure.code, json.loads(body or b"{}")
        except ValueError:
            return failure.code, {}


def load_vmd_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "check_vmd", Path(__file__).resolve().parent / "check_vmd_export_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def take_angles(path: Path, frame: int) -> dict[str, float]:
    """Each take joint's local rotation angle at `frame`, in degrees, keyed by its name."""
    import math
    vmd = load_vmd_check()
    joints, rows = vmd.take_kinematics(path)
    angles = {}
    for joint in joints:
        at = joint["at"] + (3 if joint["channels"] == 6 else 0)
        matrix = vmd.matrix_from_order(joint["order"], rows[frame][at:at + 3])
        trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
        angles[joint["name"]] = round(angle, 3)
    return angles


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    pmx = next((path for path in PMX_CANDIDATES if path.is_file()), None)
    if pmx is None:
        print("  skipped: no PMX fixture on this machine")
        return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed; the character path cannot run")
        return 0
    engine = ROOT / "dist" / "engine"
    for stage in ("rig_import", "retarget_rig", "vmd_export"):
        if not (engine / exe(stage)).is_file():
            print(f"  skipped: the installed engine has no {stage} (run build.cmd)")
            return 0

    room = Path(tempfile.mkdtemp(prefix="vmdcharacter_"))
    ok = []
    try:
        project = fixture(room)
        for name in ("engine", "models", "data"):
            link_tree(str(ROOT / "dist" / name), str(room / name))
        take_source = project / "motion.bvh"
        if not take_source.is_file():
            print("  skipped: the fixture has no recorded take")
            return 0
        incoming = room / "characters" / ".incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pmx, incoming / pmx.name)

        global PORT
        PORT = pick_port(PORT)
        server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(room)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                    break
                except OSError:
                    time.sleep(0.25)

            started = time.time()
            status, imported = call("POST", "/api/characters",
                                    {"name": pmx.name})
            character = imported.get("id") if isinstance(imported, dict) else None
            got = status == 200 and bool(character)
            ok.append(got)
            print(f"  the PMX imports through Blender ({status}, {character!r}) -> "
                  f"{'OK' if got else 'FAIL'}")
            if not got:
                print(f"    {imported}")
                print("FAIL")
                return 1
            print(f"    import took {time.time() - started:.1f}s")

            status, receipt = call("POST", f"/api/projects/demo/characters/{character}/take", {})
            built = status == 200 and bool(receipt.get("take_stat"))
            ok.append(built)
            print(f"  the recorded take retargets onto it ({status}) -> "
                  f"{'OK' if built else 'FAIL'}")
            if not built:
                print(f"    {receipt}")
                print("FAIL")
                return 1

            status, exported = call("POST", "/api/projects/demo/vmd",
                                    {"character": character, "face": False})
            wrote = (status == 200 and exported.get("character") == character
                     and (project / "motion.vmd").is_file())
            ok.append(wrote)
            print(f"  the VMD is written from that take ({status}, "
                  f"{exported.get('vmd_stat')}) -> {'OK' if wrote else 'FAIL'}")
            if not wrote:
                print(f"    {exported}")
                print("FAIL")
                return 1

            # The baked surface carries the uv layer and the per-triangle material when the rig
            # has them: the preview textures what it draws from these two streams.
            baked_path = project / "characters" / character / "char_mesh.json"
            baked = (json.loads(baked_path.read_text(encoding="utf-8"))
                     if baked_path.is_file() else {})
            uv_stream = project / "characters" / character / "char_uv.f32"
            material_stream = project / "characters" / character / "char_material.u32"
            sized = (baked.get("uv") == "char_uv.f32"
                     and baked.get("material") == "char_material.u32"
                     and uv_stream.is_file() and material_stream.is_file()
                     and uv_stream.stat().st_size == baked.get("vertex_count", 0) * 2 * 4
                     and material_stream.stat().st_size == baked.get("triangle_count", 0) * 4)
            ok.append(sized)
            print(f"  the baked surface carries uv and material "
                  f"({baked.get('vertex_count')} vertices, {baked.get('triangle_count')} "
                  f"triangles) -> {'OK' if sized else 'FAIL'}")

            # The character as a skinned glTF, from the same import: the route is a rewrite of
            # rig.bin, and what comes back has to be a glTF with a skin rather than a skeleton.
            status, glb = call("POST", f"/api/characters/{character}/glb", {})
            glb_file = room / "characters" / character / "character.glb"
            shaped = (status == 200 and bool(glb.get("glb_stat")) and glb_file.is_file()
                      and glb_file.read_bytes()[:4] == b"glTF")
            ok.append(shaped)
            print(f"  the character writes a skinned GLB ({status}, "
                  f"{glb.get('glb_stat')}) -> {'OK' if shaped else 'FAIL'}")
            if shaped:
                import struct
                data = glb_file.read_bytes()
                size, kind = struct.unpack_from("<II", data, 12)
                document = json.loads(data[20:20 + size])
                skinned = (len(document.get("skins") or []) == 1
                           and len(document["skins"][0]["joints"]) >= 100
                           and "JOINTS_0" in document["meshes"][0]["primitives"][0]["attributes"])
                ok.append(skinned)
                print(f"  and it carries the skin: {len(document['skins'][0]['joints'])} "
                      f"joints -> {'OK' if skinned else 'FAIL'}")
            served_url = ("http://127.0.0.1:%d/api/characters/%s/character.glb"
                          % (PORT, urllib.parse.quote(character)))
            with urllib.request.urlopen(served_url, timeout=60) as reply:
                served = reply.read()
            same = served[:4] == b"glTF" and len(served) > 1000
            ok.append(same)
            print(f"  the file is served back, {len(served)} bytes -> "
                  f"{'OK' if same else 'FAIL'}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()

        # Which VMD keys to compare, and which take frame each one sits on: the writer
        # resamples the take onto the fixed 30 Hz clock, so key k is take frame k * ratio.
        take_file = project / "characters" / character / "take.bvh"
        vmd = load_vmd_check()
        delivered = vmd.read_vmd(project / "motion.vmd")
        key_frames = max(record["frame"] for records in delivered["bones"].values()
                         for record in records) + 1
        header = take_file.read_text(encoding="utf-8")
        declared = int(next(line for line in header.splitlines()
                            if line.startswith("Frames:")).split(":")[1])
        frame_time = float(next(line for line in header.splitlines()
                                if line.startswith("Frame Time:")).split(":")[1])
        ratio = (1.0 / frame_time) / 30.0
        whole = round(ratio)
        if whole > 0 and abs(ratio - whole) < 1e-6:
            ratio = whole
        sampled = sorted({key_frames // 2, key_frames - 1})
        wanted = {key: take_angles(take_file,
                                   min(int(round(key * ratio)), declared - 1))
                  for key in sampled}
        script = room / "apply.py"
        script.write_text(APPLY, encoding="utf-8")
        measured = subprocess.run([str(blender), "--background", "--factory-startup",
                                   "--disable-autoexec", "--python-exit-code", "1",
                                   "--python", str(script), "--", str(pmx),
                                   str(project / "motion.vmd"), json.dumps(sampled)],
                                  capture_output=True, text=True)
        report = None
        for line in (measured.stdout or "").splitlines():
            if line.startswith("MEASURE: "):
                report = json.loads(line[len("MEASURE: "):])
        if report is None:
            print("  Blender reported nothing: "
                  + ((measured.stdout or "") + (measured.stderr or ""))[-300:])
            print("FAIL")
            return 1

        worst = 0.0
        worst_bone = ""
        compared = 0
        for frame, entry in report.items():
            if not entry["finite"]:
                ok.append(False)
                print(f"  frame {frame}: a pose matrix is not finite -> FAIL")
            reference = wanted.get(int(frame), {})
            for name, angle in entry["angles"].items():
                if name not in reference:
                    continue
                compared += 1
                gap = abs(angle - reference[name])
                if gap > worst:
                    worst, worst_bone = gap, name
        agree = compared > 0 and worst <= TOLERANCE
        ok.append(agree)
        print(f"  {compared} bone angles at keys {sampled}: worst "
              f"{worst_bone or '-'} {worst:.2f} deg against the take "
              f"(limit {TOLERANCE}) -> {'OK' if agree else 'FAIL'}")
        print("OK" if all(ok) else "FAIL")
        return 0 if all(ok) else 1
    finally:
        if os.environ.get("KEEP_ROOM"):
            print(f"  room kept at {room}")
        else:
            shutil.rmtree(room, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
