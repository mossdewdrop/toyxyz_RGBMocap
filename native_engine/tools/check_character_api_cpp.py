"""Check the character endpoints the assembly panel talks to.

The library lives at the root now: `POST /characters` imports a rig through the
shipping stage, `GET /characters` lists what is there, `GET .../<name>/skeleton`
returns the rest positions the panel draws and picks against, and `GET/POST
.../<name>/map` reads and saves the slots. The refusals matter as much as the
successes: a missing source, a name that is not a bone, a slot that is not a slot
and a path that walks out of `characters/`.

The check also lays out a pre-library project (`projects/legacy/characters/old`)
and expects one server start to adopt it: the rig and its records move into the
shared library, the take stays in the project, and the recorded upload paths are
re-pointed at the library's `.incoming`. A second start must change nothing.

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
    # A pre-library layout one server start should adopt: the character moves into the
    # shared library, the take stays in the project, and both JSON records re-point at
    # the library's `.incoming`. Its rig.json is deliberately unreadable, so the adopted
    # copy never surfaces in the list and the import assertions below stay unambiguous.
    legacy = root / "projects" / "legacy"
    old_home = legacy / "characters" / "old"
    old_incoming = legacy / "characters" / ".incoming"
    old_incoming.mkdir(parents=True)
    old_home.mkdir(parents=True)
    (old_home / "rig.json").write_text('"not a rig"', encoding="utf-8")
    (old_incoming / "x.pmx").write_text("model", encoding="utf-8")
    old_upload = old_incoming.as_posix() + "/x.pmx"
    (old_home / "import.json").write_text(json.dumps({"source": old_upload}), encoding="utf-8")
    (old_home / "take.bvh").write_text("MOTION\n", encoding="utf-8")
    (legacy / "project.json").write_text(json.dumps({"export": {"pmx": old_upload}}),
                                         encoding="utf-8")

    def spawn(p: int) -> subprocess.Popen:
        return subprocess.Popen([str(SERVER), "--port", str(p), "--root", str(root)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def await_ready(p: int) -> bool:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                status, _ = request(p, "/api/health")
            except OSError:
                time.sleep(0.3)
                continue
            if status == 200:
                return True
            time.sleep(0.3)
        return False

    port = free_port()
    server = spawn(port)
    ok = True
    try:
        if not await_ready(port):
            print("  the server did not become ready")
            return 1

        adopted = (root / "characters" / "old" / "rig.json").is_file()
        kept_take = (old_home / "take.bvh").is_file()
        moved_upload = ((root / "characters" / ".incoming" / "x.pmx").is_file()
                        and not (old_incoming / "x.pmx").exists())
        new_upload = (root / "characters" / ".incoming" / "x.pmx").as_posix()
        record = json.loads((root / "characters" / "old" / "import.json").read_text(encoding="utf-8"))
        manifest = json.loads((legacy / "project.json").read_text(encoding="utf-8"))
        rewritten = record.get("source") == new_upload and manifest.get("export", {}).get("pmx") == new_upload
        migrated = adopted and kept_take and moved_upload and rewritten
        ok &= bool(migrated)
        print(f"  startup adoption: rig moved={adopted} take kept={kept_take} "
              f"upload moved={moved_upload} paths rewritten={rewritten} -> "
              f"{'OK' if migrated else 'FAIL'}")

        def snapshot() -> dict:
            marks = {}
            for base in (root / "characters", root / "projects"):
                for path in sorted(base.rglob("*")):
                    marks[str(path.relative_to(root))] = path.is_dir()
            return marks

        before = snapshot()
        server.terminate()
        server.wait(timeout=15)
        port = free_port()
        server = spawn(port)
        if not await_ready(port):
            print("  the restarted server did not become ready")
            return 1
        stable = snapshot() == before
        ok &= stable
        print(f"  second start changes nothing: {'OK' if stable else 'FAIL'}")

        status, body = request(port, "/api/characters")
        empty = status == 200 and body == {"characters": []}
        ok &= bool(empty)
        print(f"  empty list first: {status} -> {'OK' if empty else 'FAIL'}")

        status, _ = request(port, "/api/characters",
                            {"source": str(room / "nothing.fbx")})
        ok &= status == 400
        print(f"  missing source refused: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, body = request(port, "/api/characters",
                               {"source": str(source)})
        imported = status == 200 and body and body.get("bones") == 149
        ok &= bool(imported)
        print(f"  import stage: {body} -> {'OK' if imported else 'FAIL'}")

        status, body = request(port, "/api/characters")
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

        status, body = request(port, f"/api/characters/{encoded}/skeleton")
        bones = (body or {}).get("bones", [])
        has_rest = bones and all(len(bone.get("rest", [])) == 3 for bone in bones)
        skeleton_ok = status == 200 and len(bones) == 149 and has_rest
        ok &= bool(skeleton_ok)
        print(f"  skeleton: {len(bones)} bones with rest positions -> "
              f"{'OK' if skeleton_ok else 'FAIL'}")

        status, body = request(port, f"/api/characters/{encoded}/map")
        slots = (body or {}).get("body", {})
        filled = sum(1 for value in slots.values() if value)
        inferred = status == 200 and filled >= 18
        ok &= inferred
        print(f"  inferred map: {filled}/22 body slots -> {'OK' if inferred else 'FAIL'}")

        status, body = request(port, f"/api/characters/{encoded}/map",
                              {"body": {"LeftToeBase": slots.get("LeftFoot")}})
        saved = (status == 200
                 and (body or {}).get("body", {}).get("LeftToeBase") == slots.get("LeftFoot"))
        on_disk = (root / "characters" / name / "map.json").is_file()
        ok &= bool(saved and on_disk)
        print(f"  save: {'persisted' if saved and on_disk else 'NOT persisted'} -> "
              f"{'OK' if saved and on_disk else 'FAIL'}")

        status, body = request(port, "/api/characters")
        mine = next((one for one in (body or {}).get("characters", [])
                     if one.get("id") == name), None)
        remembered = status == 200 and mine is not None and mine.get("map") is True
        ok &= remembered
        print(f"  list remembers the map: {'yes' if remembered else 'no'} -> "
              f"{'OK' if remembered else 'FAIL'}")

        status, _ = request(port, f"/api/characters/{encoded}/map",
                            {"body": {"LeftToeBase": "jnt_999"}})
        ok &= status == 400
        print(f"  unknown bone refused: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, _ = request(port, f"/api/characters/{encoded}/map",
                            {"body": {"Bogus": "jnt_001"}})
        ok &= status == 400
        print(f"  unknown slot refused: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, _ = request(port, "/api/characters/..%2F..%2Fproject.json/map")
        ok &= status in (400, 403, 404)
        print(f"  traversal refused: {status} -> {'OK' if status in (400, 403, 404) else 'FAIL'}")

        status, _ = request(port, "/api/characters/nobody/map")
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
