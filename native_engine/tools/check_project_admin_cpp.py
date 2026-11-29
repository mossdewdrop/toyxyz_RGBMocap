"""Check the project admin routes: detail, copy, take addressing, people edits.

The workspace addresses a take as `<parent>/takes/<window>`, renames people, copies
a project (Save Project As) and reads a person's thumbnail. This drives those
routes against a throwaway root.

usage: check.cmd check_project_admin_cpp.py
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import browser, dump  # noqa: E402

SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8881
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            body = reply.read()
            try:
                return reply.status, json.loads(body or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                return reply.status, body
    except urllib.error.HTTPError as failure:
        raw = failure.read()
        try:
            return failure.code, json.loads(raw or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return failure.code, raw


def fixture(root: Path) -> None:
    project = root / "projects" / "demo"
    (project / "people" / "person_0001").mkdir(parents=True)
    (project / "project.json").write_text(json.dumps(
        {"frames": 10, "fps": 30.0, "width": 640, "height": 360}), encoding="utf-8")
    (project / "people.json").write_text(json.dumps({
        "version": 1, "active": 1,
        "people": [{"id": 1, "name": "Person 1", "checked": True, "color": "#56b6a7",
                    "preview": "people/person_0001",
                    "takes": [{"project": "takes/0_5", "first": 0, "end": 5}]},
                   {"id": 2, "name": "Person 2", "checked": False, "color": "#4e79a7",
                    "preview": "people/person_0002"}]}), encoding="utf-8")
    (project / "people" / "person_0001" / "thumbnail.png").write_bytes(PNG)
    # A take folder, laid out the way make_take writes it.
    take = project / "takes" / "0_5"
    (take / "people" / "person_0001").mkdir(parents=True)
    (take / "project.json").write_text(json.dumps(
        {"frames": 5, "fps": 30.0, "person_frames": [0, 5],
         "people_root": "../..", "person_id": 1}), encoding="utf-8")
    (take / "motion.bvh").write_bytes(b"HIERARCHY" + b"\n")
    # The root project has a delivered motion too, so both downloads can be named.
    (project / "motion.bvh").write_bytes(b"HIERARCHY" + b"\n")
    shutil.copytree(ROOT / "web", root / "web")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="admin_root_"))
    fixture(root)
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

        status, detail = call("GET", "/api/projects/demo")
        listed = (status == 200 and detail.get("id") == "demo"
                  and detail.get("rel") == "demo"
                  and len(detail.get("people", [])) == 2)
        ok.append(listed)
        print(f"  detail: status={status} id={detail.get('id')} rel={detail.get('rel')} -> "
              f"{'OK' if listed else 'FAIL'}")

        status, body = call("GET", "/api/projects/demo/people/1/thumbnail.png")
        thumb = status == 200 and body[:8] == PNG[:8]
        ok.append(thumb)
        print(f"  thumbnail: status={status} png={thumb} -> {'OK' if thumb else 'FAIL'}")

        status, _ = call("GET", "/api/projects/demo/people/2/thumbnail.png")
        missing_thumb = status == 404
        ok.append(missing_thumb)
        print(f"  missing thumbnail: {status} -> {'OK' if missing_thumb else 'FAIL'}")

        # Ticking a person says who is reconstructed; it must not steal the
        # timeline's focus, which only an explicit activation does.
        status, renamed = call("POST", "/api/projects/demo/person",
                               {"person": 2, "name": "Dancer", "checked": True})
        stored = json.loads((root / "projects/demo/people.json").read_text(encoding="utf-8"))
        entry = {person["id"]: person for person in stored.get("people", [])}.get(2, {})
        rename_ok = (status == 200 and entry.get("name") == "Dancer"
                     and entry.get("checked") is True
                     and stored.get("active") == 1)
        ok.append(rename_ok)
        print(f"  rename + check: status={status} people={entry} -> "
              f"{'OK' if rename_ok else 'FAIL'}")

        status, activated = call("POST", "/api/projects/demo/person",
                                 {"person": 2, "activate": True})
        activate_ok = status == 200 and activated.get("active") == 2
        ok.append(activate_ok)
        print(f"  activate: status={status} active={activated.get('active')} -> "
              f"{'OK' if activate_ok else 'FAIL'}")

        # Downloads carry the person's name; a take adds its number in that list.
        def disposition(path: str) -> str:
            reply = urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=10)
            value = reply.headers.get("Content-Disposition", "")
            reply.close()
            return value

        active_name = disposition("/api/projects/demo/motion.bvh")
        take_name = disposition("/api/projects/demo/takes/0_5/motion.bvh")
        named = ('filename="Dancer.bvh"' in active_name
                 and 'filename="Person 1_take_01.bvh"' in take_name)
        ok.append(named)
        print(f"  download names: {active_name} | {take_name} -> "
              f"{'OK' if named else 'FAIL'}")

        status, _ = call("POST", "/api/projects/demo/person",
                         {"person": 1, "name": "x" * 80})
        too_long = status == 400
        status2, _ = call("POST", "/api/projects/demo/person",
                          {"person": 1, "name": "bad\nname"})
        control = status2 == 400
        ok.append(too_long and control)
        print(f"  name guards: long={status} control={status2} -> "
              f"{'OK' if too_long and control else 'FAIL'}")

        take_path = "/api/projects/" + urllib.parse.quote("demo/takes/0_5")
        status, take = call("GET", take_path)
        take_ok = (status == 200 and take.get("rel") == "demo/takes/0_5"
                   and take.get("frames") == 5)
        ok.append(take_ok)
        print(f"  take detail: status={status} rel={take.get('rel')} -> "
              f"{'OK' if take_ok else 'FAIL'}")

        status, payload = call("GET", take_path + "/motion.bvh")
        take_file = status == 200 and payload == b"HIERARCHY\n"
        ok.append(take_file)
        print(f"  take file: status={status} -> {'OK' if take_file else 'FAIL'}")

        status, _ = call("GET", "/api/projects/demo/takes/../takes/0_5")
        escaped = status in (403, 404)
        ok.append(escaped)
        print(f"  take traversal: {status} -> {'OK' if escaped else 'FAIL'}")

        # The viewport state (camera + overlay switches) belongs to the project.
        view = {"yaw": 1.5, "pitch": 0.2, "distance": 3.0, "pan": [0, 0, 0], "view": "front"}
        settings = {"grid": True, "bones": False, "motionPath": False}
        status, saved_project = call("POST", "/api/projects/demo/workspace",
                                     {"view": view, "settings": settings})
        detail = call("GET", "/api/projects/demo")[1]
        stored = detail.get("workspace") or {}
        bad_view = call("POST", "/api/projects/demo/workspace", {"view": {"yaw": "wide"}})[0]
        bad_flag = call("POST", "/api/projects/demo/workspace",
                        {"settings": {"grid": "yes"}})[0]
        workspace_ok = (status == 200
                        and stored.get("view", {}).get("view") == "front"
                        and stored.get("settings", {}).get("bones") is False
                        and bad_view == 400 and bad_flag == 400)
        ok.append(workspace_ok)
        print(f"  workspace: saved={bool(stored)} guards={bad_view}/{bad_flag} -> "
              f"{'OK' if workspace_ok else 'FAIL'}")

        # A person's colour drives the mesh, the timeline row and the path.
        status, changed = call("POST", "/api/projects/demo/person",
                               {"person": 1, "color": "#ff8800"})
        stored = json.loads((root / "projects" / "demo" / "people.json").read_text(
            encoding="utf-8"))
        colour = next((person.get("color") for person in stored.get("people", [])
                       if person.get("id") == 1), None)
        bad_status, _ = call("POST", "/api/projects/demo/person",
                             {"person": 1, "color": "#ff88"})
        colour_ok = status == 200 and colour == "#ff8800" and bad_status == 400
        ok.append(colour_ok)
        print(f"  person colour: status={status} stored={colour} bad={bad_status} -> "
              f"{'OK' if colour_ok else 'FAIL'}")

        # Retiring a project asks twice, and the first click has to be the arm: a regression
        # that made it the deletion would destroy somebody's work on one click, and nothing else
        # in the suite drives that button.
        executable = browser()
        if executable is None:
            print("  no browser installed: the retire button was not driven")
        else:
            page = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=retire")
            armed = "retire-selftest: ok" in page and "js-errors" not in page
            ok.append(armed)
            print(f"  retiring asks twice and the first click only arms "
                  f"-> {'OK' if armed else 'FAIL'}")

        # The browser asks for this on its own; answering it is what keeps a swallowed 404
        # visible in the console instead of buried under a noise line.
        status, _ = call("GET", "/favicon.ico")
        favicon = status == 204
        ok.append(favicon)
        print(f"  the unprompted favicon request is answered: {status} -> "
              f"{'OK' if favicon else 'FAIL'}")

        # The Blender bundle's zip is the export dialog's only way to get a .blend out. The
        # route packs the project's own `blend/` folder, streams it and removes the archive,
        # so nothing about it is observable afterwards — the response is the evidence.
        status, _ = call("GET", "/api/projects/demo/blend.zip")
        absent = status == 404
        bundle = root / "projects" / "demo" / "blend"
        (bundle / "surfaces").mkdir(parents=True)
        (bundle / "scene.blend").write_bytes(b"BLENDER-v300" + b"0" * 64)
        (bundle / "surfaces" / "body.bin").write_bytes(bytes(range(64)))
        status, packed = call("GET", "/api/projects/demo/blend.zip")
        names, members = [], {}
        if status == 200 and isinstance(packed, (bytes, bytearray)):
            with zipfile.ZipFile(io.BytesIO(packed)) as archive:
                names = [info.filename for info in archive.infolist()]
                members = {info.filename: archive.read(info) for info in archive.infolist()}
        archive = root / "projects" / "demo" / "blend.zip"
        for _ in range(40):
            if not archive.exists():
                break
            time.sleep(0.05)
        removed = not archive.exists()
        zipped = (status == 200 and names == ["scene.blend", "surfaces/body.bin"]
                  and members.get("surfaces/body.bin") == bytes(range(64))
                  and members.get("scene.blend") == b"BLENDER-v300" + b"0" * 64
                  and removed)
        ok.append(absent and zipped)
        print(f"  blend.zip: before={404 if absent else '?'} entries={names} "
              f"removed={removed} -> {'OK' if absent and zipped else 'FAIL'}")

        # A project mounted into `projects/` from elsewhere is a real layout on a machine with
        # big media on another drive. Its id has to be the name it is reachable by: an id built
        # by resolving the link first reads `../../…`, and every sub-route then refuses it while
        # the page shows the project open with nothing in it.
        mounted = root / "mounted"
        mounted.mkdir(parents=True, exist_ok=True)
        (mounted / "project.json").write_text(json.dumps({"frames": 4, "fps": 30.0}),
                                             encoding="utf-8")
        subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "projects" / "linked"),
                        str(mounted)], capture_output=True, text=True)
        status, listing = call("GET", "/api/projects")
        rows = listing if isinstance(listing, list) else []
        listed_id = next((row.get("id") for row in rows if row.get("id") == "linked"), None)
        status, linked = call("GET", "/api/projects/linked")
        status_contacts, _ = call("GET", "/api/projects/linked/contacts")
        linked_ok = (listed_id == "linked" and status == 200 and linked.get("id") == "linked"
                     and status_contacts == 200)
        ok.append(linked_ok)
        print(f"  a linked project keeps its name: listed={listed_id} id={linked.get('id')} "
              f"sub-route={status_contacts} -> {'OK' if linked_ok else 'FAIL'}")

        (bundle / "scene.blend").unlink()
        (bundle / "surfaces" / "body.bin").unlink()
        (bundle / "surfaces").rmdir()
        status, _ = call("GET", "/api/projects/demo/blend.zip")
        empty = status == 404
        ok.append(empty)
        print(f"  an empty bundle is refused: {status} -> {'OK' if empty else 'FAIL'}")

        # FlowHMR refuses clips past its temporal context before loading models.
        long_folder = root / "projects" / "long"
        long_folder.mkdir(parents=True, exist_ok=True)
        (long_folder / "project.json").write_text(json.dumps(
            {"frames": 6000, "fps": 30.0, "width": 640, "height": 480}), encoding="utf-8")
        (long_folder / "input.mp4").write_bytes(b"0")
        status, detail = call("POST", "/api/jobs", {"project": "long", "from": "people"})
        refused = status == 422 and b"5000" in (detail if isinstance(detail, bytes) else
                                                json.dumps(detail).encode())
        ok.append(refused)
        print(f"  frame limit: {status} -> {'OK' if refused else 'FAIL'}")

        # Run settings: the hand pass, the camera sampling and the resource mode.
        status, settings = call("GET", "/api/projects/demo/options")
        defaults_ok = (status == 200 and settings.get("camera_interval") == 0
                       and settings.get("compute_mode") == "auto")
        status, saved = call("POST", "/api/projects/demo/options",
                             {"camera_interval": 5, "compute_mode": "low_memory"})
        state = json.loads((root / "projects" / "demo" / "project.json").read_text(
            encoding="utf-8"))
        options_ok = (defaults_ok and status == 200 and saved.get("camera_interval") == 5
                      and saved.get("compute_mode") == "low_memory"
                      and state.get("flow_options", {}).get("camera_interval") == 5
                      and state.get("compute_mode") == "low_memory")
        ok.append(options_ok)
        print(f"  options: camera_interval={saved.get('camera_interval')} "
              f"compute_mode={saved.get('compute_mode')} -> "
              f"{'OK' if options_ok else 'FAIL'}")
        bad_interval, _ = call("POST", "/api/projects/demo/options", {"camera_interval": 7})
        bad_mode, _ = call("POST", "/api/projects/demo/options", {"compute_mode": "turbo"})
        bad_switch, _ = call("POST", "/api/projects/demo/options", {"fast_sam": "yes"})
        refused = bad_interval == 400 and bad_mode == 400 and bad_switch == 400
        ok.append(refused)
        print(f"  option guards: {bad_interval}/{bad_mode}/{bad_switch} -> "
              f"{'OK' if refused else 'FAIL'}")

        # The reference's Fast SAM switches round-trip, and HaMeR pins the two it
        # needs exactly like `saved_options` in the Python tree.
        status, saved = call("POST", "/api/projects/demo/options",
                             {"fast_sam": False, "sam_batch4": False,
                              "sam_gpu_crop": False, "sam_hand_stride4": False,
                              "background": True, "hamer": False})
        stored = json.loads((root / "projects" / "demo" / "project.json").read_text(
            encoding="utf-8")).get("flow_options", {})
        switches_ok = (status == 200 and stored.get("fast_sam") is False
                       and stored.get("sam_batch4") is False
                       and stored.get("sam_gpu_crop") is False
                       and stored.get("sam_hand_stride4") is False
                       and stored.get("background") is True
                       and saved.get("background") is True
                       and saved.get("fast_sam") is False)
        ok.append(switches_ok)
        print(f"  flow switches: fast_sam={saved.get('fast_sam')} "
              f"background={saved.get('background')} -> "
              f"{'OK' if switches_ok else 'FAIL'}")

        status, saved = call("POST", "/api/projects/demo/options", {"hamer": True})
        pinned = (status == 200 and saved.get("fast_sam") is True
                  and saved.get("sam_hand_stride4") is True
                  and saved.get("sam_batch4") is False)
        ok.append(pinned)
        print(f"  hamer pins Fast SAM: fast_sam={saved.get('fast_sam')} "
              f"stride4={saved.get('sam_hand_stride4')} -> "
              f"{'OK' if pinned else 'FAIL'}")

        # The timeline trim is project state: it persists, it keeps the clip length
        # and it refuses ranges that do not fit.
        status, trimmed = call("POST", "/api/projects/demo/trim", {"start": 2, "end": 6})
        manifest = json.loads((root / "projects" / "demo" / "project.json")
                              .read_text(encoding="utf-8"))
        trim_ok = (status == 200 and trimmed.get("person_frames") == [2, 6]
                   and trimmed.get("frames") == 10
                   and manifest.get("person_frames") == [2, 6]
                   and manifest.get("frames") == 10)
        ok.append(trim_ok)
        print(f"  trim: status={status} window={trimmed.get('person_frames')} "
              f"frames={trimmed.get('frames')} -> {'OK' if trim_ok else 'FAIL'}")
        status, _ = call("POST", "/api/projects/demo/trim", {"start": 8, "end": 4})
        status2, _ = call("POST", "/api/projects/demo/trim", {"start": 0, "end": 99})
        status3, _ = call("POST", "/api/projects/demo/trim", {"start": 3, "end": 5})
        refused = status == 400 and status2 == 400 and status3 == 400
        ok.append(refused)
        print(f"  trim guards: {status}/{status2}/{status3} -> {'OK' if refused else 'FAIL'}")

        status, copied = call("POST", "/api/projects/demo/copy", {"name": "demo-copy"})
        target = root / "projects" / "demo-copy"
        copy_ok = (status == 201 and copied.get("id") == "demo-copy"
                   and (target / "project.json").is_file()
                   and json.loads((target / "project.json").read_text(
                       encoding="utf-8")).get("stages") == {})
        ok.append(copy_ok)
        print(f"  copy: status={status} id={copied.get('id')} -> "
              f"{'OK' if copy_ok else 'FAIL'}")

        status, _ = call("POST", "/api/projects/demo/copy", {"name": "demo-copy"})
        duplicate = status == 409
        ok.append(duplicate)
        print(f"  copy twice: {status} -> {'OK' if duplicate else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
