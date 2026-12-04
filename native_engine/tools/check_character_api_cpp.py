"""Check the character endpoints the assembly panel talks to.

`POST /characters` imports a rig through the shipping stage, `GET /characters`
lists what is there, `GET .../<name>/skeleton` returns the rest positions the panel
draws and picks against, and `GET/POST .../<name>/map` reads and saves the slots.
The refusals matter as much as the successes: a missing source, a name that is not
a bone, a slot that is not a slot and a path that walks out of `characters/`.

The check serves a temporary root, so it never writes into the repository and the
engine folder it needs is a copy of the built stage.

usage: check.cmd check_character_api_cpp.py
"""
from __future__ import annotations

import os
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from runtime_names import exe

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
SERVER = RELEASE / "mocap_server.exe"
STAGE = RELEASE / "rig_import.exe"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
PROJECT = "_char_api_test"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def request(port: int, path: str, body: dict | None = None,
            method: str | None = None) -> tuple[int, dict | None]:
    url = f"http://127.0.0.1:{port}{path}"
    data = None if body is None else json.dumps(body).encode()
    ask = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"))
    if data is not None:
        ask.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(ask, timeout=180) as answer:
            raw = answer.read()
            return answer.status, json.loads(raw) if raw[:1] in (b"{", b"[") else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except Exception:  # noqa: BLE001 - a non-JSON error body is not interesting
            return error.code, None


def main() -> int:
    if not SERVER.is_file() or not STAGE.is_file() or not SCRIPT.is_file():
        print("  skipped: mocap_server / rig_import are not built")
        return 0
    if not FIXTURE.is_dir():
        print("  skipped: the local fixture is absent")
        return 0
    source = FIXTURE / "Anna - Regular.FBX"
    if not source.is_file():
        print("  skipped: the fixture has no Regular FBX")
        return 0

    room = Path(tempfile.mkdtemp(prefix="char-api-"))
    root = room / "root"
    (root / "engine").mkdir(parents=True)
    shutil.copy2(STAGE, root / "engine" / exe(STAGE.stem))
    shutil.copy2(SCRIPT, root / "engine" / SCRIPT.name)
    project = root / "projects" / PROJECT
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"frames": 12, "fps": 30.0,
                                                      "width": 640, "height": 360}),
                                          encoding="utf-8")

    port = free_port()
    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = True
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                status, _ = request(port, "/api/health")
            except OSError:
                time.sleep(0.3)
                continue
            if status == 200:
                break
            time.sleep(0.3)
        else:
            print("  the server did not become ready")
            return 1

        status, body = request(port, f"/api/projects/{PROJECT}/characters")
        empty = status == 200 and body == {"characters": []}
        ok &= bool(empty)
        print(f"  empty list first: {status} -> {'OK' if empty else 'FAIL'}")

        status, _ = request(port, f"/api/projects/{PROJECT}/characters",
                            {"source": str(room / "nothing.fbx")})
        ok &= status == 400
        print(f"  missing source refused: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, body = request(port, f"/api/projects/{PROJECT}/characters",
                               {"source": str(source)})
        imported = status == 200 and body and body.get("bones") == 149
        ok &= bool(imported)
        print(f"  import stage: {body} -> {'OK' if imported else 'FAIL'}")

        status, body = request(port, f"/api/projects/{PROJECT}/characters")
        ids = [one["id"] for one in (body or {}).get("characters", [])]
        # The id is the file stem sanitised to one path component, so the check reads
        # it back rather than assuming the file name survives.
        listed = status == 200 and len(ids) == 1
        ok &= bool(listed)
        print(f"  list after import: {ids} -> {'OK' if listed else 'FAIL'}")
        # A character id may hold a space ("Anna - Regular"); a URL may not, so the
        # check encodes the id the way a browser does.
        name = ids[0] if listed else "anna"
        encoded = urllib.parse.quote(name, safe="")

        status, body = request(port, f"/api/projects/{PROJECT}/characters/{encoded}/skeleton")
        bones = (body or {}).get("bones", [])
        has_rest = bones and all(len(bone.get("rest", [])) == 3 for bone in bones)
        skeleton_ok = status == 200 and len(bones) == 149 and has_rest
        ok &= bool(skeleton_ok)
        print(f"  skeleton: {len(bones)} bones with rest positions -> "
              f"{'OK' if skeleton_ok else 'FAIL'}")

        status, body = request(port, f"/api/projects/{PROJECT}/characters/{encoded}/map")
        slots = (body or {}).get("body", {})
        filled = sum(1 for value in slots.values() if value)
        inferred = status == 200 and filled >= 18
        ok &= inferred
        print(f"  inferred map: {filled}/22 body slots -> {'OK' if inferred else 'FAIL'}")

        status, body = request(port, f"/api/projects/{PROJECT}/characters/{encoded}/map",
                              {"body": {"LeftToeBase": slots.get("LeftFoot")}})
        saved = (status == 200
                 and (body or {}).get("body", {}).get("LeftToeBase") == slots.get("LeftFoot"))
        on_disk = (project / "characters" / name / "map.json").is_file()
        ok &= bool(saved and on_disk)
        print(f"  save: {'persisted' if saved and on_disk else 'NOT persisted'} -> "
              f"{'OK' if saved and on_disk else 'FAIL'}")

        status, body = request(port, f"/api/projects/{PROJECT}/characters")
        remembered = status == 200 and body and body["characters"][0].get("map") is True
        ok &= remembered
        print(f"  list remembers the map: {'yes' if remembered else 'no'} -> "
              f"{'OK' if remembered else 'FAIL'}")

        status, _ = request(port, f"/api/projects/{PROJECT}/characters/{encoded}/map",
                            {"body": {"LeftToeBase": "jnt_999"}})
        ok &= status == 400
        print(f"  unknown bone refused: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, _ = request(port, f"/api/projects/{PROJECT}/characters/{encoded}/map",
                            {"body": {"Bogus": "jnt_001"}})
        ok &= status == 400
        print(f"  unknown slot refused: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, _ = request(port, f"/api/projects/{PROJECT}/characters/..%2F..%2Fproject.json/map")
        ok &= status in (400, 403, 404)
        print(f"  traversal refused: {status} -> {'OK' if status in (400, 403, 404) else 'FAIL'}")

        status, _ = request(port, f"/api/projects/{PROJECT}/characters/nobody/map")
        ok &= status == 404
        print(f"  unknown character: {status} -> {'OK' if status == 404 else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(room, ignore_errors=True)

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
