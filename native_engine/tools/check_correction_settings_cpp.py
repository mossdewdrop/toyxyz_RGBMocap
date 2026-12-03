"""Check the correction-options API and what the stage is actually given.

The server exposes the correction options (preset, mode, floor, hand lock) and
stores them in the project, or in the shared scene record when the project is
part of a people group. `mocap_server --correction-args` prints the arguments the
stage would receive, so the round trip is asserted where it matters.

usage: check.cmd check_correction_settings_cpp.py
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

from runtime_names import pick_port

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8865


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
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps(
        {"frames": 12, "fps": 30.0, "width": 640, "height": 360,
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    return project


def stage_arguments(root: Path, project: Path) -> list[str]:
    result = subprocess.run([str(SERVER), "--root", str(root),
                             "--correction-args", str(project)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"--correction-args failed: {result.stderr or result.stdout}")
    return (result.stdout or "").strip().split()


def value_of(arguments: list[str], flag: str) -> str | None:
    return arguments[arguments.index(flag) + 1] if flag in arguments else None


def manifest(project: Path) -> dict:
    return json.loads((project / "project.json").read_text(encoding="utf-8"))


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="correction_root_"))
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

        status, document = call("GET", "/api/projects/demo/correction")
        defaults = (status == 200 and document.get("preset") == "normal"
                    and document.get("mode") == "flat"
                    and document.get("auto_floor") is True
                    and document.get("floor") == 0.0
                    and document.get("hand_lock") is False
                    and document.get("character_foot_lock") is False
                    and document.get("shared") is False
                    and document.get("presets") == ["weak", "normal", "strong"])
        ok.append(defaults)
        print(f"  defaults: status={status} preset={document.get('preset')} "
              f"mode={document.get('mode')} auto_floor={document.get('auto_floor')} "
              f"-> {'OK' if defaults else 'FAIL'}")

        base = stage_arguments(root, project)
        base_ok = (value_of(base, "--preset") == "normal" and value_of(base, "--mode") == "flat"
                   and "--floor" not in base and "--hand-lock" not in base)
        ok.append(base_ok)
        print(f"  baseline args: preset={value_of(base, '--preset')} "
              f"mode={value_of(base, '--mode')} floor={'--floor' in base} -> "
              f"{'OK' if base_ok else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/correction",
                                {"preset": "strong", "hand_lock": True})
        arguments = stage_arguments(root, project)
        applied = (status == 200 and document.get("preset") == "strong"
                   and document.get("hand_lock") is True
                   and value_of(arguments, "--preset") == "strong"
                   and value_of(arguments, "--hand-lock") == "1"
                   and "--floor" not in arguments)
        ok.append(applied)
        print(f"  preset + hand lock: status={status} args preset="
              f"{value_of(arguments, '--preset')} hand={value_of(arguments, '--hand-lock')} -> "
              f"{'OK' if applied else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/correction",
                                {"auto_floor": False, "floor": -0.12})
        arguments = stage_arguments(root, project)
        stored = manifest(project).get("correction", {})
        floor_arg = value_of(arguments, "--floor")
        floored = (status == 200 and document.get("auto_floor") is False
                   and floor_arg is not None and abs(float(floor_arg) + 0.12) < 1e-9
                   and stored.get("auto_floor") is False
                   and abs(float(stored.get("floor", 0.0)) + 0.12) < 1e-9)
        ok.append(bool(floored))
        print(f"  manual floor: status={status} args floor={value_of(arguments, '--floor')} "
              f"stored={stored.get('floor')} -> {'OK' if floored else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/correction", {"mode": "multi_level"})
        arguments = stage_arguments(root, project)
        modelled = status == 200 and value_of(arguments, "--mode") == "multi_level"
        ok.append(modelled)
        print(f"  mode: status={status} args mode={value_of(arguments, '--mode')} -> "
              f"{'OK' if modelled else 'FAIL'}")

        # The character foot lock is kept with the correction settings but is consumed by the
        # retargeter, so the correct stage's own arguments must not mention it.
        status, document = call("POST", "/api/projects/demo/correction",
                                {"character_foot_lock": True})
        arguments = stage_arguments(root, project)
        stored = manifest(project).get("correction", {})
        locked = (status == 200 and document.get("character_foot_lock") is True
                  and stored.get("character_foot_lock") is True
                  and "--contacts" not in arguments and "--foot-lock" not in arguments)
        ok.append(locked)
        print(f"  character foot lock: status={status} stored={stored.get('character_foot_lock')}, "
              f"correct stage's args untouched -> {'OK' if locked else 'FAIL'}")

        rejected = []
        for payload in ({"preset": "bogus"}, {"mode": "banana"}, {"floor": "low"},
                        {"hand_lock": 1}, {"character_foot_lock": "yes"}):
            status, _ = call("POST", "/api/projects/demo/correction", payload)
            rejected.append(status == 400)
        unchanged = manifest(project).get("correction", {}).get("preset") == "strong"
        ok.append(all(rejected) and unchanged)
        print(f"  invalid values rejected: {rejected} preset={manifest(project).get('correction', {}).get('preset')}"
              f" -> {'OK' if all(rejected) and unchanged else 'FAIL'}")

        # A people group owns the floor: the scene record wins and new values are
        # written there, leaving the project's own copy alone. The record starts
        # from the anchor project's settings when it is first created.
        anchor = project / "people" / "person_0001"
        anchor.mkdir(parents=True)
        (anchor / "project.json").write_text(json.dumps(
            {"frames": 12, "fps": 30.0,
             "correction": {"auto_floor": False, "floor": -0.05, "mode": "flat"}}),
            encoding="utf-8")
        (project / "people_scene.json").write_text(json.dumps({"anchor": "people/person_0001"}),
                                                   encoding="utf-8")
        status, document = call("GET", "/api/projects/demo/correction")
        shared = (status == 200 and document.get("shared") is True
                  and document.get("auto_floor") is False
                  and abs(float(document.get("floor")) + 0.05) < 1e-9)
        ok.append(shared)
        print(f"  shared scene: status={status} shared={document.get('shared')} "
              f"floor={document.get('floor')} -> {'OK' if shared else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/correction",
                                {"auto_floor": False, "floor": -0.3})
        arguments = stage_arguments(root, project)
        scene = json.loads((project / "scene_floor.json").read_text(encoding="utf-8"))
        own = manifest(project).get("correction", {}).get("floor")
        scene_ok = (status == 200 and document.get("floor") == -0.3
                    and abs(float(scene.get("floor")) + 0.3) < 1e-9
                    and abs(float(value_of(arguments, "--floor")) + 0.3) < 1e-9
                    and abs(float(own) + 0.12) < 1e-9)
        ok.append(scene_ok)
        print(f"  scene floor wins: status={status} scene={scene.get('floor')} "
              f"project={own} args={value_of(arguments, '--floor')} -> "
              f"{'OK' if scene_ok else 'FAIL'}")

        status, _ = call("GET", "/api/projects/nope/correction")
        ok.append(status == 404)
        print(f"  missing project: {status} -> {'OK' if status == 404 else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
