"""A zipped character folder, through the application.

A PMX is published as a folder — the model and the textures beside it — and the page's picker
takes one file. `POST /characters` therefore accepts a zip: the bytes go to the upload folder like
any other file, and the importer unpacks it and imports the model inside. This drives the real
server with a zipped MMD character and asks what the rest of the application now sees:

  * the zip uploads and the character assembles with the PMX's bones;
  * its textures are published, which they are only because they were found beside the unpacked
    model;
  * `import.json` records the model the import ran on, not the zip it arrived as;
  * the export dialog's model list names the PMX — a zipped character is still an MMD model;
  * the upload refuses a file that is not a character at all.

usage: check.cmd check_character_zip_route_cpp.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_character_api_cpp import free_port, request  # noqa: E402
from runtime_names import exe  # noqa: E402

RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
SERVER = RELEASE / exe("mocap_server")
STAGE = RELEASE / exe("rig_import")
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
# The MMD fixture is outside the repository (its licence is the author's), so where it lives is
# named by the environment on a machine that keeps it elsewhere.
FIXTURE = Path(os.environ.get("MOCAP_MMD_FIXTURE", r"U:\toyxyz_RGBMocap\example_data\mmd"))
MODEL = "杏山カズサ.pmx"
PROJECT = "_char_zip_test"

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def upload(port: int, path: str, body: bytes) -> tuple[int, dict | None]:
    ask = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method="POST")
    ask.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(ask, timeout=300) as answer:
            raw = answer.read()
            return answer.status, json.loads(raw) if raw[:1] == b"{" else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, None


def main() -> int:
    for path in (SERVER, STAGE, SCRIPT):
        if not path.is_file():
            print(f"  skipped: {path.name} is not built")
            return 0
    if not (FIXTURE / MODEL).is_file():
        print("  skipped: the local MMD fixture is absent")
        return 0

    room = Path(tempfile.mkdtemp(prefix="char-zip-"))
    root = room / "root"
    (root / "engine").mkdir(parents=True)
    shutil.copy2(STAGE, root / "engine" / exe(STAGE.stem))
    shutil.copy2(SCRIPT, root / "engine" / SCRIPT.name)
    project = root / "projects" / PROJECT
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"frames": 12, "fps": 30.0,
                                                      "width": 640, "height": 360}),
                                          encoding="utf-8")

    # The character as it is published: the model beside its textures, in one file.
    bundle = room / "kazuha.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(FIXTURE.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(FIXTURE).as_posix())

    port = free_port()
    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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

        status, body = upload(port, f"/api/projects/{PROJECT}/characters?name=kazuha.zip",
                              bundle.read_bytes())
        stored = status == 200 and (body or {}).get("name") == "kazuha.zip"
        note(f"the zip uploads as one file: {status} {body} -> {'OK' if stored else 'FAIL'}")
        if not stored:
            fail("the zip upload was refused")

        status, body = request(port, f"/api/projects/{PROJECT}/characters",
                               {"name": "kazuha.zip"})
        imported = status == 200 and body and body.get("bones", 0) > 100
        if not imported:
            log = project / "log" / "rig_import.log"
            said = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
            if "mmd_tools is not installed" in said:
                print("  skipped: this Blender has no mmd_tools, so a PMX cannot be imported here")
                return 0
        note(f"the zipped character imported: {body} -> {'OK' if imported else 'FAIL'}")
        if not imported:
            print("FAIL")
            return 1

        assembled = project / "characters" / "kazuha"
        recorded = json.loads((assembled / "import.json").read_text(encoding="utf-8"))
        told = recorded.get("model_name") == MODEL and recorded.get("kind") == "pmx"
        note(f"the record names the model inside: {recorded.get('model_name')} / "
             f"{recorded.get('kind')} -> {'OK' if told else 'FAIL'}")
        if not told:
            fail("import.json did not record the model the import ran on")

        textures = assembled / "textures"
        published = sorted(one.name for one in textures.glob("*")) if textures.is_dir() else []
        note(f"the textures beside the model were published: {len(published)} -> "
             f"{'OK' if published else 'FAIL'}")
        if not published:
            fail("no textures were published from the archive")

        status, body = request(port, f"/api/projects/{PROJECT}/characters/models")
        models = [one.get("name") for one in (body or {}).get("models", [])]
        listed = status == 200 and MODEL in models
        note(f"the export list offers the PMX by its own name: {models} -> "
             f"{'OK' if listed else 'FAIL'}")
        if not listed:
            fail("the zipped character is missing from the export dialog's models")

        status, _ = upload(port, f"/api/projects/{PROJECT}/characters?name=note.txt", b"nope\n")
        refused = status == 400
        note(f"a file that is not a character is refused at upload: {status} -> "
             f"{'OK' if refused else 'FAIL'}")
        if not refused:
            fail("a .txt was accepted as a character upload")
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
