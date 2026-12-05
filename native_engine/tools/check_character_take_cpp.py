"""The character take, and the one retarget choice a user can make about it.

The app could import a character and edit its slot map but never retarget a take onto it, so
`retarget_rig --align-hands` — the option that decides whether the hand and finger rest
directions are turned onto the capture's before the transfer — had nowhere to be chosen from.
`POST /api/projects/<id>/characters/<name>/take` is that place, and this drives the real server
to check three things:

  * the route writes `take.bvh` from the project's delivered `motion.bvh`, and the receipt says
    which mode produced it, so the page cannot show one and play the other;
  * the option is *scoped*: switching it leaves every bone outside the hand chain untouched;
  * it does what it claims — the finger segments close on the source's directions and the
    fingertips land closer. Measured 2026-11-29 on Anna over the recorded take: distal knuckle
    21.3 deg -> 0.0 deg, proximal 40.1 -> 22.5, worst fingertip 0.152 -> 0.068 m; over this
    check's own synthetic take the same option reads 90.7 -> 46.4 deg and 0.156 -> 0.109 m, so
    the assertion is the ratio rather than an angle. B3's own acceptance (1.5 cm) is still not
    met; that stays open and is printed, not asserted.

usage: check.cmd check_character_take_cpp.py
"""
from __future__ import annotations

import os
import importlib.util
import json
import re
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import browser, dump, fixture  # noqa: E402

RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
SERVER = RELEASE / "mocap_server.exe"
TOOLS = Path(__file__).resolve().parent
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
PORT = 8893


def module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / file)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def rest_positions(joints) -> np.ndarray:
    out = np.zeros((len(joints), 3), dtype=float)
    for index, joint in enumerate(joints):
        parent = joint["parent"]
        out[index] = np.array(joint["offset"], dtype=float) + (out[parent] if parent >= 0 else 0.0)
    return out


def bend(first, middle, last) -> np.ndarray:
    u = middle - first
    v = last - middle
    cosine = (u * v).sum(axis=-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def hand_errors(rig, body, bindings, source_path, take_path):
    """Worst proximal bend and worst fingertip, in the character's own size."""
    source_joints, _, _, source_values = rig.read_bvh(source_path)
    joints, _, _, values = rig.read_bvh(take_path)
    sp = rig.forward(source_joints, source_values)
    cp = rig.forward(joints, values)
    source_rest = rest_positions(source_joints)
    char_rest = rest_positions(joints)
    si = {joint["name"]: index for index, joint in enumerate(source_joints)}
    ci = {joint["name"]: index for index, joint in enumerate(joints)}
    worst_proximal = 0.0
    worst_tip = 0.0
    by_slot = {slot: bone for bone, slot in bindings.items()}
    for side in ("Left", "Right"):
        char_wrist = ci[body[f"{side}Hand"]]
        src_wrist = si[f"{side}Hand"]
        for finger in FINGERS:
            bones = [by_slot.get(f"{side}Hand{finger}{p}") for p in (1, 2, 3)]
            chain = [(bone, bindings[bone]) for bone in bones if bone and bone in bindings]
            if not chain:
                continue
            char_points = [char_wrist] + [ci[bone] for bone, _ in chain]
            src_points = [src_wrist] + [si[slot] for _, slot in chain]
            span_char = sum(np.linalg.norm(char_rest[char_points[k]] - char_rest[char_points[k - 1]])
                            for k in range(1, len(char_points)))
            span_src = sum(np.linalg.norm(source_rest[src_points[k]] - source_rest[src_points[k - 1]])
                           for k in range(1, len(src_points)))
            scale = span_char / span_src if span_src > 1e-9 else 1.0
            want = sp[:, src_points[-1]] - sp[:, src_wrist]
            have = cp[:, char_points[-1]] - cp[:, char_wrist]
            worst_tip = max(worst_tip, float(np.linalg.norm(have - want * scale, axis=1).max()))
            for joint in range(len(chain) - 1):
                got = bend(cp[:, char_points[joint]], cp[:, char_points[joint + 1]],
                           cp[:, char_points[joint + 2]])
                wanted = bend(sp[:, src_points[joint]], sp[:, src_points[joint + 1]],
                              sp[:, src_points[joint + 2]])
                if joint == 0:
                    worst_proximal = max(worst_proximal, float(np.abs(wanted - got).max()))
    return worst_proximal, worst_tip


def main() -> int:
    global PORT
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    source_fbx = FIXTURE / "Anna - Regular.FBX"
    if not source_fbx.is_file():
        print("  skipped: the Anna fixture is absent")
        return 0
    sys.path.insert(0, str(TOOLS))
    from blender_path import locate

    if locate(ROOT) is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0
    engine = ROOT / "dist" / "engine"
    if not (engine / exe("rig_import")).is_file() or not (engine / exe("retarget_rig")).is_file():
        print("  skipped: the installed engine is absent or stale (run build.cmd)")
        return 0

    rig = module("check_retarget_rig", "check_retarget_rig_cpp.py")
    gate = module("check_retarget_fingers", "check_retarget_fingers_cpp.py")

    def call(method: str, path: str, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                         method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as reply:
                return reply.status, json.loads(reply.read() or b"{}")
        except urllib.error.HTTPError as failure:
            return failure.code, json.loads(failure.read() or b"{}")

    room = Path(tempfile.mkdtemp(prefix="character_take_"))
    ok = []
    try:
        # The workspace fixture: a real project with the delivered motion the route reads, and
        # the page the panel selftest drives.
        project = fixture(room)
        for name in ("engine", "models", "data"):
            link_tree(str(ROOT / "dist" / name), str(room / name))
        take_source = project / "motion.bvh"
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

            status, imported = call("POST", "/api/characters",
                                    {"source": str(source_fbx)})
            if status != 200:
                print(f"  the character import failed ({status}): {imported.get('error', '')}")
                return 1
            name = imported["id"]
            # The page asks with `encodeURIComponent`; a bare space in a path is refused
            # by http.client before the server ever sees it. The character itself lives in
            # the shared library; only its take sits under the project.
            quoted = urllib.parse.quote(name)
            base = f"/api/projects/demo/characters/{quoted}"
            lib = f"/api/characters/{quoted}"

            status, _ = call("GET", base + "/take")
            early = status == 404
            ok.append(early)
            print(f"  a character with no take reports 404 -> {'OK' if early else 'FAIL'}")

            status, _ = call("POST", base + "/take", {"align_hand": True})
            typo = status == 400
            ok.append(typo)
            print(f"  an unknown option is refused ({status}) -> {'OK' if typo else 'FAIL'}")

            written = {}
            for label, align in (("plain", False), ("aligned", True)):
                status, receipt = call("POST", base + "/take", {"align_hands": align})
                if status != 200:
                    print(f"  the {label} take failed ({status}): {receipt.get('error', '')}")
                    return 1
                status, again = call("GET", base + "/take")
                kept = (status == 200 and again.get("align_hands") is align
                        and again.get("exists") is True)
                ok.append(kept)
                print(f"  the {label} take: receipt says align_hands={again.get('align_hands')}, "
                      f"exists={again.get('exists')} -> {'OK' if kept else 'FAIL'}")
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{base}/take.bvh",
                                            timeout=60) as reply:
                    path = room / f"{label}.bvh"
                    path.write_bytes(reply.read())
                    written[label] = path

            plain_joints, plain_frames, _, plain_values = rig.read_bvh(written["plain"])
            aligned_joints, aligned_frames, _, aligned_values = rig.read_bvh(written["aligned"])
            shaped = (len(plain_joints) == len(aligned_joints)
                      and plain_frames == aligned_frames and plain_frames > 1)
            ok.append(shaped)
            print(f"  both takes carry {len(plain_joints)} bones over {plain_frames} frames -> "
                  f"{'OK' if shaped else 'FAIL'}")
            if not shaped:
                return 1
            laid = ((project / "characters" / name / "take.bvh").is_file()
                    and (room / "characters" / name / "rig.json").is_file())
            ok.append(laid)
            print(f"  the take lands in the project, the rig in the library -> "
                  f"{'OK' if laid else 'FAIL'}")

            # A take says what it was made from — the motion, the map, the rig — and says when
            # one of them has moved since. Editing the slot map and not re-baking leaves a file
            # that looks current and is not.
            status, fresh = call("GET", base + "/take")
            made = status == 200 and fresh.get("stale") is False and bool(fresh.get("inputs"))
            ok.append(made)
            print(f"  a fresh take reports its inputs and is not stale -> "
                  f"{'OK' if made else 'FAIL'}")
            _, current = call("GET", lib + "/map")
            used = set((current.get("body") or {}).values()) | set(
                (current.get("fingers") or {}).values())
            _, skeleton = call("GET", lib + "/skeleton")
            spare = next((bone["name"] for bone in skeleton.get("bones", [])
                          if bone["name"] not in used), None)
            if spare is None:
                print("  every bone is already mapped: the staleness case was not exercised")
            else:
                status, _ = call("POST", lib + "/map", {"body": {"LeftToeBase": spare}})
                status, drifted = call("GET", base + "/take")
                reported = status == 200 and drifted.get("stale") is True
                ok.append(reported)
                print(f"  and the map being edited makes it stale -> "
                      f"{'OK' if reported else 'FAIL'}")

            # The character foot lock reads the correction's stances, so a project without
            # them is refused; with them the take is solved on the character's legs, the
            # setting under the correction panel is what the route applies when the request
            # does not say, a take built under the other answer is stale, and a frozen root
            # cannot be combined with it.
            status, refused = call("POST", base + "/take", {"foot_lock": True})
            ok.append(status == 409)
            print(f"  foot lock without a correction result: {status} "
                  f"({refused.get('error', '')[:60]}) -> {'OK' if status == 409 else 'FAIL'}")
            recorded = ROOT / "projects" / "_native_sam_test" / "person_001"
            shutil.copy2(recorded / "corrected_initial_contacts.npz",
                         project / "corrected_initial_contacts.npz")
            (project / "corrected_initial_correction.json").write_text(
                json.dumps({"floor": -0.013}), encoding="utf-8")
            call("POST", "/api/projects/demo/correction", {"character_foot_lock": True})
            status, receipt = call("POST", base + "/take", {"foot_lock": True})
            _, again = call("GET", base + "/take")
            solved = json.loads((project / "characters" / name / "foot_lock.json")
                                .read_text(encoding="utf-8")) if status == 200 else {}
            asked = (status == 200 and again.get("foot_lock") is True
                     and "contacts" in (again.get("inputs") or {})
                     and solved.get("solved") is True and again.get("stale") is False)
            ok.append(asked)
            print(f"  foot lock asked for: status={status} receipt foot_lock={again.get('foot_lock')} "
                  f"contacts input={'contacts' in (again.get('inputs') or {})} solved={solved.get('solved')} "
                  f"-> {'OK' if asked else 'FAIL'}")
            status, document = call("POST", "/api/projects/demo/correction",
                                    {"character_foot_lock": False})
            _, drifted = call("GET", base + "/take")
            setting = (status == 200 and document.get("character_foot_lock") is False
                       and drifted.get("stale") is True)
            ok.append(setting)
            print(f"  the setting turned off makes the locked take stale: stale={drifted.get('stale')} "
                  f"-> {'OK' if setting else 'FAIL'}")
            call("POST", "/api/projects/demo/correction", {"character_foot_lock": True})
            status, receipt = call("POST", base + "/take", {})
            _, settled = call("GET", base + "/take")
            followed = (status == 200 and receipt.get("foot_lock") is True
                        and settled.get("stale") is False)
            ok.append(followed)
            print(f"  the setting on: a take asked for without the option is locked and current "
                  f"(foot_lock={receipt.get('foot_lock')}, stale={settled.get('stale')}) -> "
                  f"{'OK' if followed else 'FAIL'}")
            status, _ = call("POST", base + "/take", {"foot_lock": True, "root_motion": "in-place"})
            ok.append(status == 400)
            print(f"  foot lock with in-place root motion: {status} -> "
                  f"{'OK' if status == 400 else 'FAIL'}")
            call("POST", "/api/projects/demo/correction", {"character_foot_lock": False})
            call("POST", base + "/take", {"align_hands": False})

            slots = json.loads((room / "characters" / name / "map.json")
                               .read_text(encoding="utf-8"))
            fingers = slots["fingers"]
            body = slots["body"]
            bindings = {bone: slot for bone, (slot, _) in gate.expected_bindings(fingers).items()}

            # The option turns a bone's *children*, so what it can move is the forearm, its
            # hand and everything hanging off the hand — by anatomy, nothing else. Compared on
            # posed positions rather than on channel values: an unmapped bone keeps its rest
            # rotation but is free to spell that frame with the other Euler branch.
            by_name = {joint["name"]: joint for joint in plain_joints}
            allowed = set()
            for side in ("Left", "Right"):
                root = by_name[body[f"{side}ForeArm"]]
                allowed.add(root["name"])
                for joint in plain_joints:
                    walk = joint["parent"]
                    while walk >= 0:
                        if plain_joints[walk]["name"] == root["name"]:
                            allowed.add(joint["name"])
                            break
                        walk = plain_joints[walk]["parent"]
            posed_plain = rig.forward(plain_joints, plain_values)
            posed_aligned = rig.forward(aligned_joints, aligned_values)
            moved = [joint["name"] for index, joint in enumerate(plain_joints)
                     if float(np.abs(posed_plain[:, index] - posed_aligned[:, index]).max()) > 1e-4]
            # The FBX is the same take in the other format: the route wrote it, nothing served
            # it, and no check asked for it — an option that existed and could not be used.
            status, fbx_receipt = call("POST", base + "/take",
                                       {"align_hands": True, "fbx": True})
            local = project / "characters" / name / "take.fbx"
            wrote = (status == 200 and fbx_receipt.get("fbx") is True and local.is_file()
                     and local.stat().st_size > 0)
            served_fbx = b""
            if wrote:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{PORT}{base}/take.fbx", timeout=60) as reply:
                    served_fbx = reply.read()
            real = bool(wrote and served_fbx == local.read_bytes() and b"FBX" in served_fbx[:32])
            ok.append(wrote and real)
            print(f"  the FBX half: written and served "
                  f"({local.stat().st_size if local.is_file() else 0} bytes) -> "
                  f"{'OK' if wrote and real else 'FAIL'}")

            stray = [bone for bone in moved if bone not in allowed]
            scoped = bool(moved) and not stray
            ok.append(scoped)
            print(f"  {len(moved)} of {len(plain_joints)} bones move between the two takes, "
                  f"{len(stray)} outside the two arms' hands -> {'OK' if scoped else 'FAIL'}")
            for line in stray[:4]:
                print(f"    {line}")

            plain_proximal, plain_tip = hand_errors(rig, body, bindings, take_source,
                                                    written["plain"])
            aligned_proximal, aligned_tip = hand_errors(rig, body, bindings, take_source,
                                                       written["aligned"])
            print(f"  proximal knuckle, source vs character: {plain_proximal:.1f} deg plain, "
                  f"{aligned_proximal:.1f} deg aligned")
            print(f"  worst fingertip: {plain_tip:.3f} m plain, {aligned_tip:.3f} m aligned "
                  f"(B3 asks for 0.015 m; still open)")
            # Relative, because the absolute angles belong to the take's own fingers: on the
            # recorded take the same option reads 40.1 -> 22.5 deg and 0.152 -> 0.068 m, and on
            # the synthetic one both are larger while the ratio holds.
            better = (aligned_proximal < plain_proximal * 0.75
                      and aligned_tip < plain_tip * 0.85)
            ok.append(better)
            print(f"  the option closes the knuckle and the fingertip -> "
                  f"{'OK' if better else 'FAIL'}")

            # The panel is what the user was given, so a headless page has to drive it: open
            # the assembly dialog, bake a take, turn the box, and see the take come back with
            # the other mode.
            page = browser()
            if page is None:
                print("  no browser installed: the panel was not driven")
            else:
                # The panel bakes two takes and adds a character: its polling needs more
                # virtual time than a page that draws once (the budget is spent 150 ms per poll).
                url = f"http://127.0.0.1:{PORT}/?project=demo&selftest=assembly"
                dom = dump(page, url, 720, budget=360000)
                report = re.search(r"assembly-selftest: (ok|fail)([^<\"]*)", dom)
                if report is None:
                    # Seen on a loaded machine: the first dump comes back before the panel reaches
                    # its finish line, and the check then said only "reported nothing". One retry
                    # turns that into a pass without hiding a real break — that reports nothing
                    # twice — and the dump size says whether the page ran at all.
                    dom = dump(page, url, 720, budget=360000)
                    report = re.search(r"assembly-selftest: (ok|fail)([^<\"]*)", dom)
                # `diag.js` records a handler that threw into the document this dump is read from.
                quiet = "js-errors" not in dom
                ok.append(quiet)
                print(f"  the page threw nothing -> {'OK' if quiet else 'FAIL'}")
                if report is None:
                    print(f"  the panel selftest reported nothing (dump {len(dom)} bytes) -> FAIL")
                    ok.append(False)
                else:
                    panel_ok = report.group(1) == "ok"
                    ok.append(panel_ok)
                    print(f"  the panel: {' '.join(report.group(0).split())[:400]}")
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
