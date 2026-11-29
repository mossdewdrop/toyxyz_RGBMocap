"""Character presets (B6): the second character costs minutes, not an hour.

A card is the file a character came from plus the slot map assembled for it, kept beside the
installation because it is a property of the rig rather than of any one project. It is the
reusable half of B6 that the PMX reader and the 51-entry name table made possible: without it,
every new project re-imports the same file and walks 22 slots by hand.

This drives the real server end to end:

  * a character that was assembled can be saved as a card, and the card carries the file, the
    kind, the map and whether that file is still there;
  * adding a character from a card is one request, and the map it applies is the assembled one —
    proved by the take: the character added from a card and the one assembled by hand retarget
    to the *same bytes*;
  * a card whose file has moved reports it (the list says so, and adding it refuses with a
    reason instead of importing half a character);
  * a card name is one path component: a name that walks out of `presets/` is refused, and an
    unknown preset is a 404;
  * a card can be removed, and the list drops it.

  * a card's picture is uploaded by the page (nothing here renders a mesh) and served back
    byte for byte, and a body that is not a PNG is refused.

What this does not establish: a card never ships character *files* — only their paths and a
picture of the skeleton — so a shared card is only useful on a machine that has the mesh at the
same place.

usage: check.cmd check_character_presets_cpp.py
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

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, fixture  # noqa: E402

FIXTURE = Path(r"U:\toyxyz_RGBMocap\example_data\Anna")
# The smallest real PNG there is (1x1, alpha only): the route checks the signature and
# the size, and what it must not do is invent a picture of its own.
PNG = (b"\x89PNG\r\n\x1a\n" b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01" b"\x08\x06\x00\x00\x00" b"\x1f\x15\xc4\x89" b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00" b"\x05\x00\x01\r\n-\xb4" b"\x00\x00\x00\x00IEND\xaeB`\x82")
PORT = 8894


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            body = reply.read()
            return reply.status, json.loads(body or b"{}")
    except urllib.error.HTTPError as failure:
        body = failure.read()
        return failure.code, json.loads(body or b"{}")


def slots_of(document) -> dict:
    """A map as a flat {slot: bone} so two maps compare without their metadata."""
    out = {}
    for group in ("body", "fingers"):
        for slot, bone in (document.get(group) or {}).items():
            out[slot] = bone
    return out


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    source_fbx = FIXTURE / "Anna - Regular.FBX"
    if not source_fbx.is_file():
        print("  skipped: the Anna fixture is absent")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_path import locate

    if locate(ROOT) is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0
    engine = ROOT / "dist" / "engine"
    if not (engine / "rig_import.exe").is_file():
        print("  skipped: the installed engine is absent or stale (run build.cmd)")
        return 0

    room = Path(tempfile.mkdtemp(prefix="presets_"))
    ok = []
    try:
        demo = fixture(room)
        for name in ("engine", "models", "data"):
            subprocess.run(["cmd", "/c", "mklink", "/J", str(room / name),
                            str(ROOT / "dist" / name)], capture_output=True, text=True)
        # A second project with the same delivered take: adding the card there has to produce
        # what assembling by hand in the first one produced.
        second = room / "projects" / "second"
        shutil.copytree(demo, second)

        server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(room)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                    break
                except OSError:
                    time.sleep(0.25)

            status, empty = call("GET", "/api/presets")
            fresh = status == 200 and empty.get("presets") == []
            ok.append(fresh)
            print(f"  a fresh installation has no presets -> {'OK' if fresh else 'FAIL'}")

            status, imported = call("POST", "/api/projects/demo/characters",
                                    {"source": str(source_fbx)})
            if status != 200:
                print(f"  the character import failed ({status}): {imported.get('error', '')}")
                return 1
            character = imported["id"]
            print(f"  imported {character}: {imported['bones']} bones")

            # Assemble something the inference would not produce, so that "the card carries
            # the assembly" is a claim neither the map that is inferred on read nor the take
            # can satisfy by accident.
            _, skeleton = call("GET", f"/api/projects/demo/characters/{character}/skeleton")
            _, guessed = call("GET", f"/api/projects/demo/characters/{character}/map")
            taken = set((guessed.get("body") or {}).values()) | set(
                (guessed.get("fingers") or {}).values())
            spare = next((bone["name"] for bone in skeleton.get("bones", [])
                          if bone["name"] not in taken), None)
            if spare is None:
                print("  every bone is already mapped: cannot assemble a distinguishing slot")
                return 1
            status, assembled = call("POST", f"/api/projects/demo/characters/{character}/map",
                                     {"body": {"LeftToeBase": spare}})
            if status != 200 or (assembled.get("body") or {}).get("LeftToeBase") != spare:
                print(f"  could not assemble the slot ({status})")
                return 1
            print(f"  assembled LeftToeBase -> {spare}, which inference did not pick")

            status, card = call("POST", "/api/presets",
                                {"from_project": "demo", "from_character": character})
            # The server records paths the way it was given them, which is forward-slash; the
            # comparison is on the resolved path, not on the spelling.
            shaped = (status == 200 and card.get("kind") == "fbx"
                      and Path(card.get("source", "")).resolve() == source_fbx.resolve()
                      and card.get("map") is True and card.get("source_exists") is True)
            ok.append(shaped)
            print(f"  saved the character as a card: kind={card.get('kind')} "
                  f"map={card.get('map')} source_exists={card.get('source_exists')} -> "
                  f"{'OK' if shaped else 'FAIL'}")

            # The picture: a card cannot draw one itself, so the page uploads it and the
            # route stores only what is really a PNG.
            def upload(raw, path):
                request = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}{path}", data=raw, method="POST",
                    headers={"Content-Type": "image/png"})
                try:
                    with urllib.request.urlopen(request, timeout=30) as reply:
                        return reply.status, json.loads(reply.read() or b"{}")
                except urllib.error.HTTPError as failure:
                    return failure.code, {}

            kept, uploaded = upload(PNG, f"/api/presets/{character}/thumbnail")
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/presets/{character}/thumbnail",
                    timeout=30) as reply:
                served = reply.read()
                kind = reply.headers.get("Content-Type", "")
            # The page asks for `thumbnail.png` because an <img> wants an extension; both
            # spellings are the same resource and both have to answer.
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/presets/{character}/thumbnail.png",
                    timeout=30) as reply:
                spelled = reply.read()
            fine = (kept == 200 and uploaded.get("bytes") == len(PNG) and served == PNG
                    and spelled == PNG and kind.startswith("image/png"))
            ok.append(fine)
            print(f"  the card's thumbnail goes in and comes back ({len(served)} bytes, {kind}) "
                  f"-> {'OK' if fine else 'FAIL'}")

            missing, _ = upload(b"not a png at all", f"/api/presets/{character}/thumbnail")
            refused = missing == 400
            ok.append(refused)
            print(f"  a body that is not a PNG is refused ({missing}) -> "
                  f"{'OK' if refused else 'FAIL'}")

            # A card says whether the file behind it is still the same file. `source_exists`
            # only answers "is it there"; a rig edited in place would apply the card's map to a
            # body it was not assembled for.
            scratch = room / "scratch-source.mmd"
            scratch.write_bytes(b"first")
            status, drifting = call("POST", "/api/presets",
                                    {"source": str(scratch), "id": "scratch"})
            if status != 200:
                print(f"  could not make a card from a plain file ({status}): "
                      f"{drifting.get('error', '')}")
                return 1
            _, before = call("GET", "/api/presets")
            fresh = any(item["id"] == "scratch" and item["source_changed"] is False
                        for item in before.get("presets", []))
            scratch.write_bytes(b"first and then some")
            _, after = call("GET", "/api/presets")
            stale = any(item["id"] == "scratch" and item["source_changed"] is True
                        for item in after.get("presets", []))
            ok.append(fresh and stale)
            print(f"  a card reports when its file has changed since ({fresh}/{stale}) -> "
                  f"{'OK' if fresh and stale else 'FAIL'}")
            call("DELETE", "/api/presets/scratch")

            status, listed = call("GET", "/api/presets")
            found = status == 200 and [item["id"] for item in listed.get("presets", [])] == [character]
            pictured = any(item.get("thumbnail") is True for item in listed.get("presets", []))
            ok.append(pictured)
            print(f"  the list says the card has a picture -> {'OK' if pictured else 'FAIL'}")
            ok.append(found)
            print(f"  the card is listed -> {'OK' if found else 'FAIL'}")

            # Refusals: a card name is one path component, and an unknown one is not a card.
            status, _ = call("POST", "/api/presets",
                             {"from_project": "demo", "from_character": "../../etc"})
            traversal = status == 403
            ok.append(traversal)
            print(f"  a card name that walks out of presets/ is refused ({status}) -> "
                  f"{'OK' if traversal else 'FAIL'}")

            status, _ = call("POST", "/api/projects/second/characters", {"preset": "nope"})
            unknown = status == 404
            ok.append(unknown)
            print(f"  an unknown preset is refused ({status}) -> {'OK' if unknown else 'FAIL'}")

            # The point of a card: one request, and the map is the one that was assembled.
            status, added = call("POST", "/api/projects/second/characters", {"preset": character})
            if status != 200:
                print(f"  adding from the card failed ({status}): {added.get('error', '')}")
                return 1
            via_card = (added.get("mapped") is True and added.get("id") == character)
            ok.append(via_card)
            print(f"  added from the card with its map -> {'OK' if via_card else 'FAIL'}")

            _, first = call("GET", f"/api/projects/demo/characters/{character}/map")
            _, other = call("GET", f"/api/projects/second/characters/{character}/map")
            same_map = slots_of(first) == slots_of(other)
            carried = (other.get("body") or {}).get("LeftToeBase") == spare
            ok.append(same_map and carried)
            print(f"  the card's map is the assembled map ({len(slots_of(first))} entries, "
                  f"LeftToeBase {spare}) -> {'OK' if same_map and carried else 'FAIL'}")

            # And the stronger claim: the two characters retarget to the same take.
            takes = {}
            for project in ("demo", "second"):
                status, receipt = call(
                    "POST", f"/api/projects/{project}/characters/{character}/take",
                    {"align_hands": True})
                if status != 200:
                    print(f"  the {project} take failed ({status}): {receipt.get('error', '')}")
                    return 1
                takes[project] = (room / "projects" / project / "characters" / character /
                                  "take.bvh").read_bytes()
            identical = takes["demo"] == takes["second"]
            ok.append(identical)
            print(f"  both characters retarget to the same take "
                  f"({len(takes['demo'])} bytes) -> {'OK' if identical else 'FAIL'}")

            # Adding a card over a character that already exists re-imports it, and the import
            # used to replace the folder: the operator's slot map and the take they baked went
            # with it, silently. Both have to survive, and the take has to report that the rig it
            # was made from has been rewritten since.
            status, _ = call("POST", "/api/projects/second/characters", {"preset": character})
            folder = second / "characters" / character
            survived = status == 200 and (folder / "map.json").is_file() and                 (folder / "take.bvh").is_file()
            status, drifted = call("GET", f"/api/projects/second/characters/{character}/take")
            told = status == 200 and drifted.get("stale") is True
            ok.append(survived and told)
            print(f"  adding a card over an existing character keeps its map and take, and the "
                  f"take turns stale ({survived}/{told}) -> "
                  f"{'OK' if survived and told else 'FAIL'}")

            # Re-saving the same character keeps its map, so that is allowed; a bare file under
            # the same id would replace a card that has one, which is refused rather than done.
            status, again = call("POST", "/api/presets",
                                 {"from_project": "demo", "from_character": character})
            replaced_ok = status == 200
            status, refused_replace = call("POST", "/api/presets",
                                           {"source": str(source_fbx), "id": character})
            kept = status == 409 and "map" in refused_replace.get("error", "").lower()
            ok.append(replaced_ok and kept)
            print(f"  re-saving a card keeps its map ({replaced_ok}), a bare file may not "
                  f"replace one that has a map ({status}) -> "
                  f"{'OK' if replaced_ok and kept else 'FAIL'}")

            # A card whose file has moved says so instead of failing at import time.
            card_path = room / "presets" / character / "card.json"
            saved = json.loads(card_path.read_text(encoding="utf-8"))
            saved["source"] = str(room / "moved" / "nothing.fbx")
            card_path.write_text(json.dumps(saved), encoding="utf-8")
            _, listed = call("GET", "/api/presets")
            missing = any(item["id"] == character and item["source_exists"] is False
                          for item in listed.get("presets", []))
            ok.append(missing)
            print(f"  a card whose file has moved reports it -> {'OK' if missing else 'FAIL'}")
            status, refused = call("POST", "/api/projects/second/characters",
                                   {"preset": character})
            declined = status == 400
            ok.append(declined)
            print(f"  adding that card is refused with a reason ({status}) -> "
                  f"{'OK' if declined else 'FAIL'}")

            # A character can be retired the way a project can: moved to characters/.trash, so a
            # delete is recoverable, and the list stops offering it.
            status, retired = call("DELETE", f"/api/projects/second/characters/{character}")
            trash = Path(retired.get("trash", "")).name if retired else ""
            where = second / "characters" / ".trash"
            kept_aside = (status == 200 and bool(trash) and (where / trash).is_dir())
            _, remaining = call("GET", "/api/projects/second/characters")
            gone = all(item["id"] != character for item in remaining.get("characters", []))
            ok.append(kept_aside and gone)
            print(f"  a character is retired to .trash and leaves the list ({kept_aside}/{gone}) -> "
                  f"{'OK' if kept_aside and gone else 'FAIL'}")

            status, removed = call("DELETE", f"/api/presets/{character}")
            status2, after = call("GET", "/api/presets")
            gone = status == 200 and after.get("presets") == []
            ok.append(gone)
            print(f"  the card can be removed -> {'OK' if gone else 'FAIL'}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
    finally:
        shutil.rmtree(room, ignore_errors=True)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
