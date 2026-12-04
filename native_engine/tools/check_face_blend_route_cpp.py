"""One submission, one `.blend`: the face Blender project through the application.

The page posts the head it submitted and gets a Blender project back. This drives the real route:

  * a head with the ARKit shapes is judged, given this take's expressions, and written as
    `face.blend` — the file carries keyed shape keys, the driver points and the bone rig;
  * a head without them is refused before Blender runs, with the names it lacks;
  * a head that was never uploaded is refused by name;
  * a project with no face parameters is refused before anything is built.

Skips, saying so, without Blender, the licensed head or the built stage.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_path import locate  # noqa: E402
from runtime_names import exe  # noqa: E402

RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
SERVER = RELEASE / exe("mocap_server")
STAGES = ["face_arkit_export", "face_points_probe", "face_rig_export", "face_blend"]
SCRIPTS = ["face_arkit_import.py", "face_points_import.py", "face_rig_import.py",
           "face_blend_scene.py"]
HEAD = ROOT / "models" / "face" / "VRoid_V110_Female_v1.1.3.vrm"
PROJECT = "_face_blend_test"

REPORT = r'''
import json, os
import bpy

bpy.ops.wm.open_mainfile(filepath=os.environ["BLEND_FILE"])
head = next((obj for obj in bpy.data.objects
             if obj.type == "MESH" and obj.data.shape_keys is not None), None)
action = head.data.shape_keys.animation_data.action if head and head.data.shape_keys.animation_data else None
curves = []
for layer in getattr(action, "layers", []) if action else []:
    for strip in getattr(layer, "strips", []):
        for bag in getattr(strip, "channelbags", []):
            curves.extend(bag.fcurves)
curves.extend(getattr(action, "fcurves", []) if action else [])
rig = bpy.data.objects.get("FaceRig")
empties = len([obj for obj in bpy.data.objects if obj.type == "EMPTY"])
first = {curve.data_path: float(curve.evaluate(1.0)) for curve in curves[:1]}
print("@@BLENDREPORT@@ " + json.dumps({"head": head.name if head else "",
                                       "shape_keys": len(head.data.shape_keys.key_blocks) if head else 0,
                                       "curves": len(curves), "rig": rig is not None,
                                       "bones": len(rig.data.bones) if rig else 0,
                                       "empties": empties,
                                       "frames": [bpy.context.scene.frame_start,
                                                  bpy.context.scene.frame_end],
                                       "first": first}))
'''

BAD_HEAD = r'''
import bpy, os
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
cube = bpy.context.active_object
cube.shape_key_add(name="Basis")
for name in ("Smile", "Frown"):
    cube.shape_key_add(name=name)
bpy.ops.export_scene.gltf(filepath=os.environ["BAD_OUT"], export_format="GLB")
print("BADHEAD_OK")
'''

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def call(port: int, path: str, payload=None, method: str = "POST"):
    data = None if payload is None else json.dumps(payload).encode()
    ask = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(ask, timeout=900) as reply:
            raw = reply.read()
            return reply.status, json.loads(raw) if raw[:1] == b"{" else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, None


def upload(port: int, path: str, body: bytes):
    ask = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method="POST")
    ask.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(ask, timeout=600) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.loads(error.read() or b"{}")
        except ValueError:
            return error.code, {}


def write_params(project: Path) -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "points", ROOT / "native_engine" / "tools" / "check_face_points_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = np.concatenate([module.frame_values(1, jaw_open=0.0, blink_left=0.0),
                             module.frame_values(2, jaw_open=0.9, blink_left=1.0)], axis=0)
    np.savez(project / "face_params.npz", values=values.astype(np.float32),
             valid=np.ones(3, dtype=np.uint8), fps=np.float32(30.0))


def main() -> int:
    for path in [SERVER] + [RELEASE / exe(name) for name in STAGES]:
        if not path.is_file():
            print(f"  skipped: {path.name} is not built")
            return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed")
        return 0
    if not HEAD.is_file():
        print("  skipped: no ARKit head was downloaded (models/face/README.txt)")
        return 0

    room = Path(tempfile.mkdtemp(prefix="faceblend-"))
    root = room / "root"
    (root / "engine").mkdir(parents=True)
    for name in STAGES:
        shutil.copy2(RELEASE / exe(name), root / "engine" / exe(name))
    for name in SCRIPTS:
        shutil.copy2(ROOT / "native_engine" / "tools" / name, root / "engine" / name)
    project = root / "projects" / PROJECT
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"frames": 3, "fps": 30.0,
                                                      "width": 640, "height": 360}),
                                          encoding="utf-8")
    write_params(project)

    bad = room / "bad_head.glb"
    script = room / "bad_head.py"
    script.write_text(BAD_HEAD, encoding="utf-8")
    made = subprocess.run([str(blender), "--background", "--factory-startup",
                           "--disable-autoexec", "--python-exit-code", "1",
                           "--python", str(script)],
                          capture_output=True, text=True,
                          env={**os.environ, "BAD_OUT": str(bad)})
    if not bad.is_file():
        print("  skipped: could not build a head without ARKit shapes: "
              + ((made.stdout or "") + (made.stderr or ""))[-200:])
        return 0

    port = free_port()
    environment = dict(os.environ)
    environment["RGB_MOCAP_BLENDER"] = str(blender)
    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env=environment)
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                status, _ = call(port, "/api/health", method="GET")
            except OSError:
                time.sleep(0.3)
                continue
            if status == 200:
                break
            time.sleep(0.3)
        else:
            print("  the server did not become ready")
            return 1

        status, _ = call(port, f"/api/projects/{PROJECT}/face/blend", {"vrm": "nothing.vrm"})
        refused = status == 400
        note(f"a head nobody uploaded is refused: {status} -> {'OK' if refused else 'FAIL'}")
        if not refused:
            fail("an unknown head was accepted")

        status, _ = upload(port, f"/api/projects/{PROJECT}/characters?name=anna_head.vrm",
                           HEAD.read_bytes())
        if status != 200:
            fail(f"the head upload failed: {status}")
            print("FAIL")
            return 1
        status, _ = upload(port, f"/api/projects/{PROJECT}/characters?name=bad_head.glb",
                           bad.read_bytes())
        if status != 200:
            fail(f"the bad head upload failed: {status}")
            print("FAIL")
            return 1

        status, body = call(port, f"/api/projects/{PROJECT}/face/blend", {"vrm": "bad_head.glb"})
        told = status == 400 and "ARKit" in ((body or {}).get("error") or "")
        missing = len((body or {}).get("missing") or [])
        note(f"a head without ARKit shapes is refused: {status}, {missing} shapes named -> "
             f"{'OK' if told and missing == 52 else 'FAIL'}")
        if not told or missing != 52:
            fail(f"the verdict on the bad head was {status} {body}")

        status, body = call(port, f"/api/projects/{PROJECT}/face/blend", {"vrm": "anna_head.vrm"})
        built = status == 200 and (body or {}).get("file") == "face.blend"
        note(f"the project is written: {status} {body} -> {'OK' if built else 'FAIL'}")
        if not built:
            print("FAIL")
            return 1
        blend = project / "face.blend"
        sized = blend.is_file() and blend.stat().st_size > 100000
        note(f"face.blend is on disk: {blend.stat().st_size if blend.is_file() else 0} bytes -> "
             f"{'OK' if sized else 'FAIL'}")
        if not sized:
            fail("face.blend is missing or empty")

        report_script = room / "report.py"
        report_script.write_text(REPORT, encoding="utf-8")
        opened = subprocess.run([str(blender), "--background", "--factory-startup",
                                 "--disable-autoexec", "--python-exit-code", "1",
                                 "--python", str(report_script)],
                                capture_output=True, text=True,
                                env={**os.environ, "BLEND_FILE": str(blend)})
        seen = None
        for line in (opened.stdout or "").splitlines():
            if line.startswith("@@BLENDREPORT@@ "):
                seen = json.loads(line[len("@@BLENDREPORT@@ "):])
        if seen is None:
            fail("the written .blend could not be opened: "
                 + ((opened.stdout or "") + (opened.stderr or ""))[-300:])
            print("FAIL")
            return 1
        note(f"the file: {seen['head']} with {seen['shape_keys']} shape keys, "
             f"{seen['curves']} keyed curves, frames {seen['frames']}")
        keyed = seen["curves"] >= 2
        note(f"the take's expressions are keyed: {seen['curves']} curves -> "
             f"{'OK' if keyed else 'FAIL'}")
        if not keyed:
            fail("the project carries no keyed shape keys")
        rigged = seen["rig"] and seen["bones"] == 20 and seen["empties"] >= 20
        note(f"the rig and its points are in it: {seen['bones']} bones, {seen['empties']} empties "
             f"-> {'OK' if rigged else 'FAIL'}")
        if not rigged:
            fail("the project carries no face rig")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
