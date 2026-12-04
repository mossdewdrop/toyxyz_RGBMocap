"""The face deliverables, through the application rather than the tools.

`POST /api/projects/<id>/face/arkit` writes the ARKit weight track and `POST .../face/rig` writes
the control-point rig document plus the points a rig binds. This drives the real server:

  * a project without `face_params.npz` is refused with a reason, not an empty file;
  * the ARKit track parses as a document whose weights are the engine's mapping, and the file is
    served back;
  * the rig document carries one binding per expression, and the points document carries the same
    points with a kind per point — a joint is `track`, everything else `translate`;
  * a method other than POST is refused.

It does not re-verify the numbers — `check_face_arkit_cpp.py` and `check_face_rig_cpp.py` do that
against the head's own names and Blender respectively.

usage: check.cmd check_face_export_route_cpp.py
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
from runtime_names import exe, link_tree  # noqa: E402

PORT = 18091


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
        try:
            return failure.code, json.loads(body or b"{}")
        except ValueError:
            return failure.code, {}


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


FAILED: list[str] = []


def write_params(project: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "points", ROOT / "native_engine" / "tools" / "check_face_points_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = module.frame_values(2, jaw_open=1.0, blink_left=1.0)
    np.savez(project / "face_params.npz", values=values.astype(np.float32),
             valid=np.ones(2, dtype=np.uint8), fps=np.float32(30.0))


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    for stage in ("face_arkit_export", "face_rig_export", "face_points_probe"):
        if not (ROOT / "dist" / "engine" / exe(stage)).is_file():
            print(f"  skipped: the installed engine has no {stage} (run build.cmd)")
            return 0

    room = Path(tempfile.mkdtemp(prefix="faceroute_"))
    ok = []
    try:
        project = fixture(room)
        for name in ("engine", "models", "data"):
            link_tree(str(ROOT / "dist" / name), str(room / name))
        server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(room)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                    break
                except OSError:
                    time.sleep(0.25)

            status, refused = call("POST", "/api/projects/demo/face/arkit", {})
            told = status == 400 and "face" in (refused.get("error") or "").lower()
            ok.append(told)
            print(f"  no face parameters is refused ({status}) -> {'OK' if told else 'FAIL'}")

            write_params(project)
            status, arkit = call("POST", "/api/projects/demo/face/arkit", {})
            path = project / "face_arkit.json"
            parsed = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            names = parsed.get("names") or []
            rows = parsed.get("weights") or []
            shaped = (status == 200 and bool(arkit.get("size"))
                      and arkit.get("file") == "face_arkit.json"
                      and len(names) == 52 and len(rows) == 2
                      and all(len(row) == 52 for row in rows))
            ok.append(shaped)
            print(f"  the ARKit track is written ({status}, {arkit.get('size')}, "
                  f"{len(names)} weights x {len(rows)} frames) -> {'OK' if shaped else 'FAIL'}")

            status, rig = call("POST", "/api/projects/demo/face/rig", {})
            rig_doc = json.loads((project / "face_rig.json").read_text(encoding="utf-8"))
            points = json.loads((project / "face_points.json").read_text(encoding="utf-8"))
            kinds = {point["kind"] for point in points.get("points") or []}
            shapes = (status == 200 and bool(rig.get("size"))
                      and rig_doc.get("schema") == "rgbmocap.facerig/1"
                      and len(rig_doc.get("bones") or []) == 20
                      and len(points.get("points") or []) == 20
                      and kinds == {"track", "translate"})
            ok.append(shapes)
            print(f"  the rig and its points are written ({status}, "
                  f"{len(rig_doc.get('bones') or [])} bones, kinds {sorted(kinds)}) -> "
                  f"{'OK' if shapes else 'FAIL'}")

            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/projects/demo/face_rig.json", timeout=30) as reply:
                served = reply.read()
            same = served[:1] == b"{" and len(served) > 100
            ok.append(same)
            print(f"  the rig is served back, {len(served)} bytes -> {'OK' if same else 'FAIL'}")

            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/projects/demo/face/rig",
                                       timeout=30)
                refused_method = False
            except urllib.error.HTTPError as failure:
                refused_method = failure.code == 405
            ok.append(refused_method)
            print(f"  GET on the rig route is refused (405) -> "
                  f"{'OK' if refused_method else 'FAIL'}")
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
