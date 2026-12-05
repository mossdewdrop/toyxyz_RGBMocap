"""The VMD deliverable, through the application rather than the tool.

`vmd_export` shipped and nothing could reach it: a format the round delivered and the product
never offered. `POST /api/projects/<id>/vmd` is that path — it takes a PMX path and uses the
project's own `motion.bvh`, plus its `face_params.npz` when the face stage has run, which are the
two inputs the writer already wants.

This drives the real server:

  * no export yet is a 404, not an empty file;
  * exporting writes `motion.vmd` at the project root and a receipt saying which PMX and whether
    a face track went in, so a stale file cannot be mistaken for a current one;
  * the file is served back and parses as a VMD whose bone count is the take's mapped bones;
  * with face parameters present the expression track appears (one key per frame per morph) and
    without them it does not;
  * a PMX path that does not exist is refused with a reason.

What it does not establish is what the format itself cannot: MMD was never run, so facing, the
±Z handedness and how the expressions look stay unverified — `check_vmd_export_cpp.py` says the
same about the file.

usage: check.cmd check_vmd_route_cpp.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from runtime_names import exe, link_tree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, browser, dump, fixture  # noqa: E402
from runtime_names import pick_port  # noqa: E402

PMX = Path(r"U:\toyxyz_RGBMocap\example_data\mmd\杏山カズサ.pmx")
CLOSE_UP = Path(r"U:\toyxyz_RGBMocap\example_data\halfbody\video.mp4")
PORT = 8900


def module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        body = failure.read()
        return failure.code, json.loads(body or b"{}")


def real_face_track(room: Path, project: Path) -> dict | None:
    """Run `face_track` over the supplied close-up and leave its output where the route reads it.

    Returns the frame count and the blink channel the export must reproduce, or None when the
    fixture or the stage is absent.
    """
    exe = ROOT / "dist" / "engine" / "face_track.exe"
    if not CLOSE_UP.is_file() or not exe.is_file():
        return None
    probe = module("check_c1c", "check_face_c1c_cpp.py")
    measured = probe.probe(CLOSE_UP)
    if measured is None:
        return None
    frames, width, height, fps, _ = measured
    take = probe.build(room / "closeup", frames, fps, width, height)
    out = project / "face_params.npz"
    result = subprocess.run([str(exe), "--project", str(take), "--person", "1",
                             "--root", str(ROOT / "dist"), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return None
    with np.load(out) as archive:
        values = archive["values"]
    return {"frames": int(values.shape[0]),
            "blink": np.maximum(values[:, 3], values[:, 4]).astype(float)}


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    if not PMX.is_file():
        print(f"  skipped: the PMX fixture is absent ({PMX})")
        return 0
    engine = ROOT / "dist" / "engine"
    if not (engine / exe("vmd_export")).is_file():
        print("  skipped: the installed engine has no vmd_export (run build.cmd)")
        return 0
    vmd = module("check_vmd", "check_vmd_export_cpp.py")

    room = Path(tempfile.mkdtemp(prefix="vmdroute_"))
    ok = []
    try:
        project = fixture(room)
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

            status, _ = call("GET", "/api/projects/demo/vmd")
            early = status == 404
            ok.append(early)
            print(f"  a project with no export reports 404 -> {'OK' if early else 'FAIL'}")

            status, _ = call("POST", "/api/projects/demo/vmd",
                             {"pmx": str(room / "nothing.pmx")})
            refused = status == 400
            ok.append(refused)
            print(f"  a PMX that does not exist is refused ({status}) -> "
                  f"{'OK' if refused else 'FAIL'}")

            # The dialog no longer types a path: it picks a character that was assembled here,
            # by the model's name. A file that was only uploaded is not offered — the model is
            # configured in the rig panel — while the route still exports one by name for a
            # headless caller.
            incoming = room / "characters" / ".incoming"
            incoming.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PMX, incoming / PMX.name)
            status, listed = call("GET", "/api/characters/models")
            names = [entry.get("name") for entry in listed.get("models") or []]
            listed_ok = status == 200 and PMX.name not in names
            ok.append(listed_ok)
            print(f"  an unassembled upload is not offered ({names}) -> "
                  f"{'OK' if listed_ok else 'FAIL'}")

            status, by_name = call("POST", "/api/projects/demo/vmd", {"model": PMX.name})
            named = (status == 200 and by_name.get("pmx_name") == PMX.name
                     and bool(by_name.get("pmx")))
            ok.append(named)
            print(f"  a model is exported by name, and the receipt names it ({status}) -> "
                  f"{'OK' if named else 'FAIL'}")

            status, _ = call("POST", "/api/projects/demo/vmd", {"model": "sub/" + PMX.name})
            refused_name = status == 400
            ok.append(refused_name)
            print(f"  a model name with a separator is refused ({status}) -> "
                  f"{'OK' if refused_name else 'FAIL'}")

            # Asking for the expression track and not getting one used to be a silent
            # downgrade: a bone-only file reported as success. The request is explicit, so the
            # refusal has to be too.
            status, refused_face = call("POST", "/api/projects/demo/vmd",
                                        {"pmx": str(PMX), "face": True})
            told = status == 400 and "face" in refused_face.get("error", "").lower()
            ok.append(told)
            print(f"  asking for an expression track with no parameters is refused ({status}) -> "
                  f"{'OK' if told else 'FAIL'}")

            status, receipt = call("POST", "/api/projects/demo/vmd", {"pmx": str(PMX)})
            if status != 200:
                print(f"  the export failed ({status}): {receipt.get('error', '')}")
                return 1
            written = (project / "motion.vmd").is_file()
            plain = (receipt.get("face") is False
                     and Path(receipt.get("pmx", "")).resolve() == PMX.resolve()
                     and bool(receipt.get("vmd_stat")) and bool(receipt.get("pmx_stat")))
            ok.append(written and plain)
            print(f"  exporting writes motion.vmd ({receipt.get('vmd_stat')}) -> "
                  f"{'OK' if written and plain else 'FAIL'}")

            # The path is remembered per project, like the other export choices: a second export
            # that names none uses the one before, and the receipt hands it back.
            status, remembered = call("POST", "/api/projects/demo/vmd", {})
            reused = (status == 200
                      and Path(remembered.get("pmx", "")).resolve() == PMX.resolve())
            ok.append(reused)
            print(f"  a second export reuses the remembered PMX ({status}) -> "
                  f"{'OK' if reused else 'FAIL'}")

            # The model-name field is the PMX's own unless a name is given; MMD shows it, and a
            # project id there is not what a user expects.
            model = vmd.read_pmx(PMX)
            official = parsed_model_name = None
            if written:
                parsed_model_name = vmd.read_vmd(project / "motion.vmd")["model"]
            named = (receipt.get("name") == "" and parsed_model_name is not None
                     and parsed_model_name.split(b"\0")[0].decode("cp932")
                     == model["name"])
            ok.append(named)
            print(f"  the model name is the PMX's own ({model['name']}) -> "
                  f"{'OK' if named else 'FAIL'}")

            status, renamed = call("POST", "/api/projects/demo/vmd",
                                   {"pmx": str(PMX), "name": "Take 1"})
            given = (status == 200 and renamed.get("name") == "Take 1"
                     and vmd.read_vmd(project / "motion.vmd")["model"].split(b"\0")[0]
                     .decode("cp932") == "Take 1")
            ok.append(given)
            print(f"  and an explicit name is used ({renamed.get('name')!r}) -> "
                  f"{'OK' if given else 'FAIL'}")

            status, again = call("GET", "/api/projects/demo/vmd")
            kept = status == 200 and again.get("exists") is True
            ok.append(kept)
            print(f"  the receipt survives and says the file is there -> "
                  f"{'OK' if kept else 'FAIL'}")

            # Served, and it parses as the writer's own output.
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/projects/demo/motion.vmd",
                    timeout=60) as reply:
                served = reply.read()
            local = (project / "motion.vmd").read_bytes()
            parses = served == local
            if parses:
                parsed = vmd.read_vmd(project / "motion.vmd")
                bones = len(parsed["bones"])
                parses = (bones == 51 and parsed["morphs"] == 0
                          and bool(parsed["ik"]))
            ok.append(parses)
            print(f"  GET motion.vmd serves the file, {len(served)} bytes, and it parses -> "
                  f"{'OK' if parses else 'FAIL'}")

            # With face parameters the expression track appears; without them it does not.
            frames, values = 3, np.zeros((3, 24), np.float32)
            values[:, 3] = [0.0, 0.5, 1.0]
            values[:, 0] = 0.5
            np.savez(project / "face_params.npz", values=values, fps=np.float32(30.0),
                     frames=np.int64(frames))
            status, faced = call("POST", "/api/projects/demo/vmd", {"pmx": str(PMX)})
            if status != 200:
                print(f"  the export with a face track failed ({status}): "
                      f"{faced.get('error', '')}")
                return 1
            parsed = vmd.read_vmd(project / "motion.vmd")
            counted = (faced.get("face") is True
                       and parsed["morphs"] == frames * 9
                       and len(parsed["bones"]) == 51)
            ok.append(counted)
            print(f"  with face parameters: {parsed['morphs']} morph keys over 9 morphs, "
                  f"{len(parsed['bones'])} bones -> {'OK' if counted else 'FAIL'}")

            status, off = call("POST", "/api/projects/demo/vmd", {"pmx": str(PMX), "face": False})
            parsed = vmd.read_vmd(project / "motion.vmd")
            quiet = status == 200 and off.get("face") is False and parsed["morphs"] == 0
            ok.append(quiet)
            print(f"  face can be switched off ({parsed['morphs']} morph keys) -> "
                  f"{'OK' if quiet else 'FAIL'}")

            # Root motion is the row's other choice: `in-place` keeps the height and freezes the
            # horizontal for an engine that drives the root itself. The receipt says which one
            # wrote the file, and the file says it in センター's x and z.
            status, inplace = call("POST", "/api/projects/demo/vmd",
                                   {"model": PMX.name, "root_motion": "in-place",
                                    "face": False})
            center = None
            if status == 200:
                written_vmd = vmd.read_vmd(project / "motion.vmd")
                for raw, records in written_vmd["bones"].items():
                    if raw.split(b"\0", 1)[0].decode("cp932", "replace") == "センター":
                        center = records
            frozen = (status == 200 and inplace.get("root_motion") == "in-place"
                      and center is not None
                      and all(abs(record["position"][0]) < 1e-6
                              and abs(record["position"][2]) < 1e-6 for record in center))
            ok.append(frozen)
            print(f"  in-place freezes the horizontal in the written file -> "
                  f"{'OK' if frozen else 'FAIL'}")

            status, _ = call("POST", "/api/projects/demo/vmd",
                             {"model": PMX.name, "root_motion": "walk"})
            refused_motion = status == 400
            ok.append(refused_motion)
            print(f"  a third root-motion word is refused ({status}) -> "
                  f"{'OK' if refused_motion else 'FAIL'}")

            # A character's own take: the retarget has already applied the hand alignment, the
            # foot pitch and the root-motion choice, so the VMD built from it carries what the
            # viewport plays. The take here is synthesized on the PMX's own bone names — the
            # shape a PMX character take has — because assembling one needs Blender.
            model = vmd.read_pmx(PMX)
            granted = [bone["name"] for bone in model["bones"] if bone["grant"] is not None]
            ik = [bone["name"] for bone in model["bones"] if bone["ik"]]
            if granted and ik:
                # The character lives in the library (its import record and its assembled
                # rig), while its take is this project's artifact.
                home = room / "characters" / "kazu"
                home.mkdir(parents=True, exist_ok=True)
                (home / "import.json").write_text(json.dumps({"source": str(PMX)}),
                                                  encoding="utf-8")
                (home / "rig.json").write_text("{}", encoding="utf-8")
                (home / "map.json").write_text("{}", encoding="utf-8")
                one = project / "characters" / "kazu"
                one.mkdir(parents=True, exist_ok=True)
                (one / "take.bvh").write_text(
                    vmd.hierarchy_take(12, sorted(granted)[0], sorted(ik)[0]),
                    encoding="utf-8")

                status, refused_take = call("POST", "/api/projects/demo/vmd",
                                            {"character": "nobody"})
                missing = status == 400
                ok.append(missing)
                print(f"  a character with no take is refused ({status}) -> "
                      f"{'OK' if missing else 'FAIL'}")

                status, _ = call("POST", "/api/projects/demo/vmd",
                                 {"character": "../demo"})
                escaped = status == 403
                ok.append(escaped)
                print(f"  a character id with a separator is refused ({status}) -> "
                      f"{'OK' if escaped else 'FAIL'}")

                status, built = call("POST", "/api/projects/demo/vmd",
                                     {"character": "kazu", "face": False})
                shaped = vmd.read_vmd(project / "motion.vmd") if status == 200 else None
                keyed = ({raw.split(b"\0", 1)[0].decode("cp932", "replace")
                          for raw in shaped["bones"]} if shaped else set())
                from_take = (status == 200 and built.get("character") == "kazu"
                             and str(built.get("take", "")).endswith("take.bvh")
                             and Path(built.get("pmx", "")).resolve() == PMX.resolve()
                             and "センター" in keyed
                             and not (keyed & {"全ての親", sorted(granted)[0], sorted(ik)[0]}))
                ok.append(from_take)
                print(f"  a character take exports with its own model "
                      f"({sorted(keyed)[:3]}...) -> {'OK' if from_take else 'FAIL'}")

                status, fresh = call("GET", "/api/projects/demo/vmd")
                tracked = (status == 200 and fresh.get("stale") is False
                           and "take" in (fresh.get("inputs") or {}))
                ok.append(tracked)
                print(f"  the receipt tracks the take {sorted(fresh.get('inputs') or {})} -> "
                      f"{'OK' if tracked else 'FAIL'}")

                kept = (one / "take.bvh").read_bytes()
                (one / "take.bvh").write_bytes(kept + b"\n")
                status, moved = call("GET", "/api/projects/demo/vmd")
                caught = (status == 200 and moved.get("stale") is True
                          and "take" in (moved.get("stale_inputs") or []))
                ok.append(caught)
                print(f"  a rebuilt take makes the file stale "
                      f"({moved.get('stale_inputs')}) -> {'OK' if caught else 'FAIL'}")
                (one / "take.bvh").write_bytes(kept)
                # Back to the body take, so the cases below start where they expect to.
                call("POST", "/api/projects/demo/vmd", {"model": PMX.name, "face": False})

            # The receipt names what the file was built from and compares it on GET: a VMD
            # whose inputs moved still loads in MMD and still animates the old take.
            status, fresh = call("GET", "/api/projects/demo/vmd")
            recorded = (status == 200 and fresh.get("stale") is False
                        and {"motion", "pmx"} <= set(fresh.get("inputs") or {}))
            ok.append(recorded)
            print(f"  a fresh export names its inputs {sorted(fresh.get('inputs') or {})} and is "
                  f"not stale -> {'OK' if recorded else 'FAIL'}")

            # With the expression track written the face parameters join the inputs, and a
            # re-run of the stage then leaves the file describing the old track.
            status, _ = call("POST", "/api/projects/demo/vmd", {"pmx": str(PMX)})
            kept_face = (project / "face_params.npz").read_bytes()
            np.savez(project / "face_params.npz", values=values, fps=np.float32(30.0),
                     frames=np.int64(frames), marker=np.zeros(4096, np.float32))
            status, edited = call("GET", "/api/projects/demo/vmd")
            named = (status == 200 and edited.get("stale") is True
                     and list(edited.get("stale_inputs") or []) == ["face"])
            ok.append(named)
            print(f"  a re-run face stage makes it stale "
                  f"({edited.get('stale_inputs')}) -> {'OK' if named else 'FAIL'}")

            (project / "face_params.npz").write_bytes(kept_face)
            status, _ = call("POST", "/api/projects/demo/vmd", {"pmx": str(PMX)})
            status, after = call("GET", "/api/projects/demo/vmd")
            cleared = (status == 200 and after.get("stale") is False
                       and set(after.get("inputs") or {}) == {"motion", "pmx", "face", "tool"})
            ok.append(cleared)
            print(f"  exporting again records the face track and clears it -> "
                  f"{'OK' if cleared else 'FAIL'}")

            # And the bone half: one appended byte makes the delivered motion a different take.
            kept_motion = (project / "motion.bvh").read_bytes()
            (project / "motion.bvh").write_bytes(kept_motion + b"\n")
            status, moved = call("GET", "/api/projects/demo/vmd")
            caught = (status == 200 and moved.get("stale") is True
                      and "motion" in (moved.get("stale_inputs") or []))
            ok.append(caught)
            print(f"  a changed motion makes it stale "
                  f"({moved.get('stale_inputs')}) -> {'OK' if caught else 'FAIL'}")
            (project / "motion.bvh").write_bytes(kept_motion)

            # The row a user reads, not just the JSON: the project's receipt is stale by
            # construction here (the motion was just rewritten and put back), so the dialog
            # has to say so, fill the PMX it remembered, and export when the button is clicked.
            panel = browser()
            if panel is None:
                print("  no browser installed: the VMD row was not driven")
            else:
                dom = dump(panel, f"http://127.0.0.1:{PORT}/?project=demo&selftest=vmd",
                           budget=60000)
                said = "vmd-selftest: ok" in dom
                if "remembered=n/a" in dom:
                    print("  no character was assembled from a PMX here, so the row had no "
                          "model to remember or export: only the stale note was exercised")
                if "js-errors" in dom:
                    print("  the page threw: see #js-errors -> FAIL")
                    said = False
                if not said:
                    for line in dom.splitlines():
                        if "vmd-selftest:" in line:
                            print("    " + line.strip()[:240])
                            break
                ok.append(said)
                print(f"  the dialog says the file is out of date and remembers the PMX "
                      f"(the export itself is driven over HTTP, above) -> "
                      f"{'OK' if said else 'FAIL'}")

            # The dialog shows the answer it was given, in every locale the page ships.
            dialog = (ROOT / "web" / "workspace.js").read_text(encoding="utf-8")
            locales = sorted((ROOT / "web" / "lang").glob("*.js"))
            shown = ('receipt.stale' in dialog and 't("dialog.export.vmdStale")' in dialog
                     and all('"dialog.export.vmdStale"' in path.read_text(encoding="utf-8")
                             for path in locales))
            ok.append(shown)
            print(f"  the dialog says so, in {len(locales)} locales -> "
                  f"{'OK' if shown else 'FAIL'}")

            # The two stages together, on real footage: `face_track` over the close-up, then the
            # route. Nothing else exercises that pair, and the expression track has a frame count
            # of its own — a longer face take than body take is legal in VMD and used here.
            close_up = real_face_track(room, project)
            if close_up is None:
                print("  the close-up or face_track is absent: the real pair was not exercised")
            else:
                status, with_face = call("POST", "/api/projects/demo/vmd", {"pmx": str(PMX)})
                if status != 200:
                    print(f"  the export with a real face track failed ({status}): "
                          f"{with_face.get('error', '')}")
                    return 1
                parsed = vmd.read_vmd(project / "motion.vmd")
                expected = close_up["frames"] * 9
                blink = close_up["blink"]
                seen = {}
                for key in parsed["morph_keys"]:
                    if key["name"].split(b"\0")[0].decode("cp932") != "まばたき":
                        continue
                    seen[key["frame"]] = key["weight"]
                tracks = (len(seen) == len(blink)
                          and all(abs(seen[frame] - blink[frame]) < 1e-5
                                  for frame in range(len(blink))))
                real = (with_face.get("face") is True and parsed["morphs"] == expected
                        and tracks and bool(with_face.get("face_stat")))
                ok.append(real)
                print(f"  face_track -> VMD on the close-up: {parsed['morphs']} keys for "
                      f"{close_up['frames']} frames, blink weights follow the channel -> "
                      f"{'OK' if real else 'FAIL'}")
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
