"""Character presets (B6): the second character costs minutes, not an hour.

A card is the file a character came from plus the slot map assembled for it, kept beside the
installation because it is a property of the rig rather than of any one project. The character
itself lives in the library now — one copy every project shares — so the checks follow the
protections that keep a shared character from being clobbered:

  * a character that was assembled can be saved as a card, and the card carries the file, the
    kind, the map and whether that file is still there;
  * importing a name the library already holds is refused (409) until the request says
    `replace: true`, and a replacing import keeps the operator's own slot leniently — the
    assembled slot survives, and the project's baked take turns stale because the rig it was
    made from has been rewritten;
  * adding the character from its card applies the card's map strictly — proved by the map the
    library then serves: the assembled slot is still the assembled slot;
  * a card whose file has moved reports it (the list says so, and adding it refuses with a
    reason instead of importing half a character);
  * a card name is one path component: a name that walks out of `presets/` is refused, and an
    unknown preset is a 404;
  * deleting the character retires the library folder to characters/.trash and each project's
    take folder to that project's own .trash, and the lists stop offering it.

  * a card's picture is uploaded by the page (nothing here renders a mesh) and served back
    byte for byte, and a body that is not a PNG is refused.

usage: check.cmd check_character_presets_cpp.py
"""
from __future__ import annotations

import os
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from runtime_names import exe, link_tree, pick_port

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, fixture  # noqa: E402

FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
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
    if not (engine / exe("rig_import")).is_file():
        print("  skipped: the installed engine is absent or stale (run build.cmd)")
        return 0

    room = Path(tempfile.mkdtemp(prefix="presets_"))
    ok = []
    try:
        # The project the take is baked in: one project is enough now, since the character
        # itself is library-wide and the protections are checked on that one copy.
        fixture(room)
        for name in ("engine", "models", "data"):
            link_tree(str(ROOT / "dist" / name), str(room / name))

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

            status, empty = call("GET", "/api/presets")
            fresh = status == 200 and empty.get("presets") == []
            ok.append(fresh)
            print(f"  a fresh installation has no presets -> {'OK' if fresh else 'FAIL'}")

            status, imported = call("POST", "/api/characters",
                                    {"source": str(source_fbx)})
            if status != 200:
                print(f"  the character import failed ({status}): {imported.get('error', '')}")
                return 1
            character = imported["id"]
            cid = urllib.parse.quote(character)
            print(f"  imported {character}: {imported['bones']} bones")

            # Assemble something the inference would not produce, so that "the card carries
            # the assembly" is a claim neither the map that is inferred on read nor the take
            # can satisfy by accident.
            _, skeleton = call("GET", f"/api/characters/{cid}/skeleton")
            _, guessed = call("GET", f"/api/characters/{cid}/map")
            taken = set((guessed.get("body") or {}).values()) | set(
                (guessed.get("fingers") or {}).values())
            spare = next((bone["name"] for bone in skeleton.get("bones", [])
                          if bone["name"] not in taken), None)
            if spare is None:
                print("  every bone is already mapped: cannot assemble a distinguishing slot")
                return 1
            status, assembled = call("POST", f"/api/characters/{cid}/map",
                                     {"body": {"LeftToeBase": spare}})
            if status != 200 or (assembled.get("body") or {}).get("LeftToeBase") != spare:
                print(f"  could not assemble the slot ({status})")
                return 1
            print(f"  assembled LeftToeBase -> {spare}, which inference did not pick")

            status, card = call("POST", "/api/presets",
                                {"from_character": character})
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

            kept, uploaded = upload(PNG, f"/api/presets/{cid}/thumbnail")
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/presets/{cid}/thumbnail",
                    timeout=30) as reply:
                served = reply.read()
                kind = reply.headers.get("Content-Type", "")
            # The page asks for `thumbnail.png` because an <img> wants an extension; both
            # spellings are the same resource and both have to answer.
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/presets/{cid}/thumbnail.png",
                    timeout=30) as reply:
                spelled = reply.read()
            fine = (kept == 200 and uploaded.get("bytes") == len(PNG) and served == PNG
                    and spelled == PNG and kind.startswith("image/png"))
            ok.append(fine)
            print(f"  the card's thumbnail goes in and comes back ({len(served)} bytes, {kind}) "
                  f"-> {'OK' if fine else 'FAIL'}")

            missing, _ = upload(b"not a png at all", f"/api/presets/{cid}/thumbnail")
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
                             {"from_character": "../../etc"})
            traversal = status == 403
            ok.append(traversal)
            print(f"  a card name that walks out of presets/ is refused ({status}) -> "
                  f"{'OK' if traversal else 'FAIL'}")

            status, _ = call("POST", "/api/characters", {"preset": "nope"})
            unknown = status == 404
            ok.append(unknown)
            print(f"  an unknown preset is refused ({status}) -> {'OK' if unknown else 'FAIL'}")

            # The library is shared, so importing a name it already holds is refused until
            # the request confirms the replacement — and that is what makes the card add
            # below carry `replace`.
            status, refused_import = call("POST", "/api/characters",
                                          {"source": str(source_fbx)})
            guarded = status == 409 and character in (refused_import.get("error") or "")
            ok.append(guarded)
            print(f"  re-importing the same file is refused until confirmed ({status}) -> "
                  f"{'OK' if guarded else 'FAIL'}")

            # The point of a card: one request, and the map it applies is the assembled one.
            status, added = call("POST", "/api/characters",
                                 {"preset": character, "replace": True})
            if status != 200:
                print(f"  adding from the card failed ({status}): {added.get('error', '')}")
                return 1
            via_card = (added.get("mapped") is True and added.get("id") == character)
            ok.append(via_card)
            print(f"  added from the card with its map -> {'OK' if via_card else 'FAIL'}")
            _, now = call("GET", f"/api/characters/{cid}/map")
            carried = (now.get("body") or {}).get("LeftToeBase") == spare
            ok.append(carried)
            print(f"  the card's map is the assembled map (LeftToeBase {spare}) -> "
                  f"{'OK' if carried else 'FAIL'}")

            # The take this project bakes from its own motion lives under the project; the
            # rig it was retargeted onto lives in the library.
            take_base = f"/api/projects/demo/characters/{cid}"
            status, receipt = call("POST", take_base + "/take", {"align_hands": True})
            if status != 200:
                print(f"  the take failed ({status}): {receipt.get('error', '')}")
                return 1
            take_file = room / "projects" / "demo" / "characters" / character / "take.bvh"
            laid = (take_file.is_file()
                    and (room / "characters" / character / "rig.json").is_file())
            ok.append(laid)
            print(f"  the take lands in the project, the rig in the library -> "
                  f"{'OK' if laid else 'FAIL'}")

            # A replacing import keeps the operator's slot leniently and rewrites the rig,
            # so the take baked from the old rig has to say it no longer describes it.
            status, again = call("POST", "/api/characters",
                                 {"source": str(source_fbx), "replace": True})
            _, drifted = call("GET", take_base + "/take")
            _, after_map = call("GET", f"/api/characters/{cid}/map")
            still = (after_map.get("body") or {}).get("LeftToeBase") == spare
            kept = (status == 200 and again.get("mapped") is True
                    and drifted.get("stale") is True and still)
            ok.append(kept)
            print(f"  a replacing import keeps the slot ({still}) and turns the take stale "
                  f"({drifted.get('stale')}) -> {'OK' if kept else 'FAIL'}")
            status, _ = call("POST", take_base + "/take", {"align_hands": True})
            _, settled = call("GET", take_base + "/take")
            fresh = status == 200 and settled.get("stale") is False
            ok.append(fresh)
            print(f"  and a rebuilt take is current again -> {'OK' if fresh else 'FAIL'}")

            # Re-saving the same character keeps its map, so that is allowed; a bare file under
            # the same id would replace a card that has one, which is refused rather than done.
            status, _ = call("POST", "/api/presets", {"from_character": character})
            resaved = status == 200
            status, refused_save = call("POST", "/api/presets",
                                        {"source": str(source_fbx), "id": character})
            bare_refused = status == 409 and "map" in refused_save.get("error", "").lower()
            ok.append(resaved and bare_refused)
            print(f"  re-saving a card keeps its map ({resaved}), a bare file may not "
                  f"replace one that has a map ({status}) -> "
                  f"{'OK' if resaved and bare_refused else 'FAIL'}")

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
            status, refused = call("POST", "/api/characters",
                                   {"preset": character})
            declined = status == 400
            ok.append(declined)
            print(f"  adding that card is refused with a reason ({status}) -> "
                  f"{'OK' if declined else 'FAIL'}")

            # The character can be retired the way a project can: the library folder moves to
            # characters/.trash and each project's take folder to that project's own .trash,
            # so a delete is recoverable, and the lists stop offering it.
            status, retired = call("DELETE", f"/api/characters/{cid}")
            trash = Path(retired.get("trash", "")).name if retired else ""
            stamp = trash[len(character) + 1:] if trash.startswith(character + "-") else ""
            kept_aside = (status == 200 and bool(trash)
                          and (room / "characters" / ".trash" / trash).is_dir()
                          and bool(stamp)
                          and (room / "projects" / "demo" / "characters" / ".trash" /
                               f"{character}-{stamp}").is_dir()
                          and not (room / "projects" / "demo" / "characters" / character).exists())
            _, remaining = call("GET", "/api/characters")
            gone = all(item["id"] != character for item in remaining.get("characters", []))
            ok.append(kept_aside and gone)
            print(f"  a character is retired to .trash with every project's take "
                  f"({kept_aside}/{gone}) -> {'OK' if kept_aside and gone else 'FAIL'}")

            status, removed = call("DELETE", f"/api/presets/{cid}")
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
