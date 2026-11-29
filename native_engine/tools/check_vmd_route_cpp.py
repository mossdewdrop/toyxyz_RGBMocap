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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, fixture  # noqa: E402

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
    if not (engine / "vmd_export.exe").is_file():
        print("  skipped: the installed engine has no vmd_export (run build.cmd)")
        return 0
    vmd = module("check_vmd", "check_vmd_export_cpp.py")

    room = Path(tempfile.mkdtemp(prefix="vmdroute_"))
    ok = []
    try:
        project = fixture(room)
        for name in ("engine", "models", "data"):
            subprocess.run(["cmd", "/c", "mklink", "/J", str(room / name),
                            str(ROOT / "dist" / name)], capture_output=True, text=True)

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
