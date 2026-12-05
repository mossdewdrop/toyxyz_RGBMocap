"""Check the BVH export-profile API and what the export stage is given.

`mocap_server --export-args` prints the arguments the export stage would receive,
so the stored profile is asserted where it matters. The stage executables are
replaced by `project_probe`, which waits when called with `--project`, so the
`from: export` start can be checked without a GPU.

usage: check.cmd check_export_settings_cpp.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from runtime_names import exe, pick_port

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "project_probe.exe"
PORT = 8866


def call(method: str, path: str, payload=None, timeout: float = 10.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def fixture(root: Path) -> Path:
    shutil.copytree(ROOT / "web", root / "web")
    tools = root / "native_engine" / "gpu_run"
    tools.mkdir(parents=True)
    for name in ("place_motion", "export_flow", "export_mesh"):
        shutil.copy2(PROBE, tools / exe(name))
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    # Correction off: with it on, the blend chain would need a real floor estimate
    # before it reaches the character check this test looks at.
    (project / "project.json").write_text(json.dumps(
        {"frames": 12, "fps": 30.0, "width": 640, "height": 360,
         "correction": {"enabled": False},
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    bare = root / "projects" / "bare"
    bare.mkdir(parents=True)
    (bare / "project.json").write_text(json.dumps(
        {"frames": 12, "fps": 30.0, "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    return project


def stage_arguments(root: Path, project: Path) -> list[str]:
    result = subprocess.run([str(SERVER), "--root", str(root), "--export-args", str(project)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"--export-args failed: {result.stderr or result.stdout}")
    return (result.stdout or "").strip().split()


def value_of(arguments: list[str], flag: str) -> str | None:
    return arguments[arguments.index(flag) + 1] if flag in arguments else None


def manifest(project: Path) -> dict:
    return json.loads((project / "project.json").read_text(encoding="utf-8"))


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="export_root_"))
    project = fixture(root)
    global PORT
    PORT = pick_port(PORT)
    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                            timeout=1) as reply:
                    if Path(json.loads(reply.read())["root"]).resolve() != root.resolve():
                        raise SystemExit(f"port {PORT} is held by another server")
                break
            except OSError:
                time.sleep(0.25)

        status, document = call("GET", "/api/projects/demo/export")
        defaults = (status == 200 and document.get("profile") == "generic"
                    and document.get("profiles") == ["generic", "biped"])
        ok.append(defaults)
        print(f"  defaults: status={status} profile={document.get('profile')} -> "
              f"{'OK' if defaults else 'FAIL'}")

        arguments = stage_arguments(root, project)
        prediction = value_of(arguments, "--prediction") or ""
        target = value_of(arguments, "--out") or ""
        base = (value_of(arguments, "--profile") == "generic"
                and prediction.endswith("corrected_initial.npz")
                and target.endswith("motion.bvh"))
        ok.append(base)
        print(f"  baseline args: profile={value_of(arguments, '--profile')} "
              f"prediction={Path(prediction).name} -> {'OK' if base else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"profile": "biped"})
        arguments = stage_arguments(root, project)
        applied = (status == 200 and document.get("profile") == "biped"
                   and value_of(arguments, "--profile") == "biped"
                   and manifest(project).get("export", {}).get("profile") == "biped")
        ok.append(applied)
        print(f"  biped: status={status} args={value_of(arguments, '--profile')} -> "
              f"{'OK' if applied else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"tpose": True})
        arguments = stage_arguments(root, project)
        tpose_ok = (status == 200 and document.get("tpose") is True
                    and document.get("profile") == "biped"
                    and value_of(arguments, "--tpose") == "1"
                    and manifest(project).get("export", {}).get("tpose") is True)
        ok.append(tpose_ok)
        print(f"  t-pose: status={status} args={value_of(arguments, '--tpose')} -> "
              f"{'OK' if tpose_ok else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"origin": True})
        arguments = stage_arguments(root, project)
        origin_ok = (status == 200 and document.get("origin") is True
                     and value_of(arguments, "--origin") == "1"
                     and manifest(project).get("export", {}).get("origin") is True)
        ok.append(origin_ok)
        print(f"  place at origin: status={status} args={value_of(arguments, '--origin')} -> "
              f"{'OK' if origin_ok else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"symmetric": True})
        arguments = stage_arguments(root, project)
        symmetric_ok = (status == 200 and document.get("symmetric") is True
                        and value_of(arguments, "--symmetric") == "1"
                        and manifest(project).get("export", {}).get("symmetric") is True)
        ok.append(symmetric_ok)
        print(f"  symmetric rest: status={status} "
              f"args={value_of(arguments, '--symmetric')} -> "
              f"{'OK' if symmetric_ok else 'FAIL'}")

        # The FBX deliverable rides on the same export pass.
        fbx_default = (document.get("fbx") is True
                       and Path(value_of(arguments, "--fbx") or "").name == "motion.fbx")
        ok.append(fbx_default)
        print(f"  fbx default: args={Path(value_of(arguments, '--fbx') or '').name} -> "
              f"{'OK' if fbx_default else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"fbx": False})
        arguments = stage_arguments(root, project)
        fbx_off = (status == 200 and document.get("fbx") is False
                   and value_of(arguments, "--fbx") is None
                   and manifest(project).get("export", {}).get("fbx") is False)
        ok.append(fbx_off)
        print(f"  fbx off: status={status} args={value_of(arguments, '--fbx')} -> "
              f"{'OK' if fbx_off else 'FAIL'}")
        call("POST", "/api/projects/demo/export", {"fbx": True})
        arguments = stage_arguments(root, project)

        # The Blender project's surface and cast options are stored the same way;
        # they only describe that deliverable, so they add no export arguments.
        status, document = call("POST", "/api/projects/demo/export",
                                {"mesh": True, "scene": True})
        stored = manifest(project).get("export", {})
        blender_ok = (status == 200 and document.get("mesh") is True
                      and document.get("scene") is True
                      and stored.get("mesh") is True and stored.get("scene") is True)
        ok.append(blender_ok)
        print(f"  blender options: status={status} mesh={document.get('mesh')} "
              f"scene={document.get('scene')} -> {'OK' if blender_ok else 'FAIL'}")
        call("POST", "/api/projects/demo/export", {"mesh": False, "scene": False})

        # The dialog reopens where it was left, so the format and the download name are
        # part of the same record — and a later partial update must not wipe them, or the
        # next export silently forgets what was chosen.
        status, document = call("POST", "/api/projects/demo/export",
                                {"format": "fbx", "name": "anna-take.fbx"})
        stored = manifest(project).get("export", {})
        remembered = (status == 200 and document.get("format") == "fbx"
                      and document.get("name") == "anna-take.fbx"
                      and stored.get("format") == "fbx"
                      and stored.get("name") == "anna-take.fbx")
        ok.append(remembered)
        print(f"  remembered: status={status} format={document.get('format')} "
              f"name={document.get('name')} -> {'OK' if remembered else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"tpose": True})
        kept = (status == 200 and document.get("format") == "fbx"
                and document.get("name") == "anna-take.fbx")
        ok.append(kept)
        print(f"  a partial update keeps them: status={status} "
              f"format={document.get('format')} name={document.get('name')} -> "
              f"{'OK' if kept else 'FAIL'}")
        call("POST", "/api/projects/demo/export", {"tpose": False})

        rejected = []
        for payload in ({"profile": "banana"}, {"profile": 1}, {}, {"tpose": "yes"},
                        {"origin": "yes"}, {"symmetric": "yes"}, {"format": "obj"},
                        {"format": 1}, {"name": ""}, {"name": "sub/dir.bvh"}, {"name": 7},
                        {"fbx": "yes"}, {"mesh": "yes"}, {"scene": "yes"}):
            status, _ = call("POST", "/api/projects/demo/export", payload)
            rejected.append(status == 400)
        unchanged = manifest(project).get("export", {}).get("profile") == "biped"
        unchanged = unchanged and manifest(project).get("export", {}).get("mesh") is False
        ok.append(all(rejected) and unchanged)
        print(f"  invalid values rejected: {rejected} -> "
              f"{'OK' if all(rejected) and unchanged else 'FAIL'}")

        status, _ = call("GET", "/api/projects/nope/export")
        ok.append(status == 404)
        print(f"  missing project: {status} -> {'OK' if status == 404 else 'FAIL'}")

        # A character assembled from a server-side path (its import record carries
        # `source`, and `.incoming` never saw it) is picked by id, not by upload
        # name: the model-only request is the refusal the character id replaces.
        # Characters live in the library at the root now.
        characters = root / "characters" / "alya"
        characters.mkdir(parents=True)
        model_file = project / "models" / "alya.pmx"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(b"pmx")
        (characters / "import.json").write_text(json.dumps(
            {"source": str(model_file.resolve()), "kind": "pmx"}), encoding="utf-8")
        (characters / "rig.json").write_text(json.dumps(
            {"kind": "pmx", "meshes": [{"name": "Face", "shape_keys": []}]}), encoding="utf-8")
        (characters / "map.json").write_text(json.dumps(
            {"body": {"Head": "Head"}}), encoding="utf-8")

        status, _ = call("POST", "/api/projects/demo/export", {"model": "alya.pmx"})
        model_only = status == 400
        print(f"  model-only misses a server-side character: {status} -> "
              f"{'OK' if model_only else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"character": "alya"})
        stored = manifest(project).get("export", {})
        character_ok = (status == 200
                        and Path(stored.get("pmx", "")).name == "alya.pmx"
                        and stored.get("character") == "alya"
                        and stored.get("pmx_name") == "alya.pmx")
        ok.append(character_ok)
        print(f"  character by id: status={status} pmx={Path(stored.get('pmx', '')).name} -> "
              f"{'OK' if character_ok else 'FAIL'}")

        model_file.unlink()
        refused = []
        for payload in ({"character": "alya"}, {"character": "no-such"},
                        {"character": "../alya"}):
            status, _ = call("POST", "/api/projects/demo/export", payload)
            refused.append(status == 400)
        ok.append(all(refused))
        print(f"  broken characters refused: {refused} -> "
              f"{'OK' if all(refused) else 'FAIL'}")

        # A blendshape head the dialog picked rides on the same record: an unknown
        # name is refused, an empty one clears the choice.
        incoming = root / "characters" / ".incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        (incoming / "kazusa_head.glb").write_bytes(b"glb")
        status, document = call("POST", "/api/projects/demo/export",
                                {"face_head": "kazusa_head.glb"})
        head_ok = (status == 200 and document.get("face_head_name") == "kazusa_head.glb"
                   and manifest(project).get("export", {}).get("face_head", "")
                   .endswith("kazusa_head.glb"))
        ok.append(head_ok)
        print(f"  face head stored: status={status} "
              f"name={document.get('face_head_name')} -> {'OK' if head_ok else 'FAIL'}")

        status, _ = call("POST", "/api/projects/demo/export", {"face_head": "nope.glb"})
        unknown_head = status == 400
        ok.append(unknown_head)
        print(f"  unknown head refused: {status} -> {'OK' if unknown_head else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/export", {"face_head": ""})
        cleared = (status == 200 and not document.get("face_head_name")
                   and manifest(project).get("export", {}).get("face_head") == "")
        ok.append(cleared)
        print(f"  empty head clears: status={status} -> {'OK' if cleared else 'FAIL'}")

        # Re-exporting must not need the motion chain again.
        status, _ = call("POST", "/api/jobs", {"project": "bare", "from": "export"})
        ok.append(status == 409)
        print(f"  export without motion: {status} -> {'OK' if status == 409 else 'FAIL'}")

        (project / "flow_prediction.npz").write_bytes(b"prediction" * 64)
        status, job = call("POST", "/api/jobs", {"project": "demo", "from": "export"})
        stages = {}
        if status == 202:
            for _ in range(40):
                time.sleep(0.25)
                stages = manifest(project).get("stages", {})
                # The stand-in prediction is not a real motion, so the chain gets
                # as far as its first late stage and stops there.
                if "flow_export" in stages or any(
                        stages.get(stage, {}).get("status") == "failed"
                        for stage in ("place", "correct", "flow_export")):
                    break
            call("POST", f"/api/jobs/{job['id']}/cancel")
            for _ in range(40):
                time.sleep(0.25)
                _, detail = call("GET", f"/api/jobs/{job['id']}")
                if detail.get("state") != "running":
                    break
        # An export-only job re-runs the late stages, never detection or reconstruction.
        skipped = not any(stage in stages for stage in ("people", "flowhmr", "hand_refine"))
        started = "place" in stages or "flow_export" in stages
        ok.append(status == 202 and skipped and started)
        print(f"  export-only job: status={status} stages={sorted(stages)} -> "
              f"{'OK' if status == 202 and skipped and started else 'FAIL'}")

        # A blend job whose character lost its model file fails loudly instead of
        # quietly delivering the recorded surface. The character's rig carries no
        # ARKit/MMD shape keys, so no face stage is wanted and the job reaches the
        # bundle step directly.
        (project / "models" / "alya.pmx").write_bytes(b"pmx")
        stored_mmd = call("POST", "/api/projects/demo/export",
                          {"character": "alya", "mmd": True})[0] == 200
        (project / "models" / "alya.pmx").unlink()
        detail = {}
        status, job = call("POST", "/api/jobs", {"project": "demo", "from": "blend"})
        log = ""
        if status == 202:
            # The stubbed stages ahead of the blend step sleep five seconds each.
            for _ in range(160):
                time.sleep(0.25)
                _, detail = call("GET", f"/api/jobs/{job['id']}")
                log = detail.get("log") or ""
                if detail.get("state") not in ("queued", "running"):
                    break
        loud = (stored_mmd and status == 202 and detail.get("state") == "failed"
                and "model file is missing" in log)
        ok.append(loud)
        print(f"  blend job without the model: state={detail.get('state')} -> "
              f"{'OK' if loud else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
