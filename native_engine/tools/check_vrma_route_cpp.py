"""The VRMA deliverable, through the application rather than the tool.

`POST /api/projects/<id>/vrma` writes the VRM animation from the project's own prediction and
leaves a receipt beside it. This drives the real server:

  * a project with no export yet is a 404, and a project with no prediction is a 400 naming
    what is missing — not an empty file;
  * exporting writes `motion.vrma`, which parses as a glTF binary carrying
    `VRMC_vrm_animation` with the humanoid bone set;
  * the receipt records the prediction it came from, and a re-decoded take marks the file stale;
  * `GET motion.vrma` serves the bytes it wrote.

What it does not establish is whether a consumer likes the animation — `check_vrma_cpp.py`
holds the bones and the numbers to the prediction; this holds the route to the file.

usage: check.cmd check_vrma_route_cpp.py
"""
from __future__ import annotations

import json
import shutil
import struct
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

PREDICTION = ROOT / "projects" / "_native_sam_test" / "person_001" / "flow_prediction.npz"
PORT = 18088   # outside the ranges Windows reserves for Hyper-V on some hosts


def gltf_shape(path: Path) -> bool:
    """A glTF binary carrying VRMC_vrm_animation and a node per humanoid bone."""
    data = path.read_bytes()
    if len(data) < 20:
        return False
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or length != len(data):
        return False
    size, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A:
        return False
    document = json.loads(data[20:20 + size].decode("utf-8"))
    extension = (document.get("extensions") or {}).get("VRMC_vrm_animation")
    if extension is None or extension.get("specVersion") != "1.0":
        return False
    bones = (extension.get("humanoid") or {}).get("humanBones") or {}
    names = [node.get("name") for node in document.get("nodes") or []]
    return len(bones) >= 50 and all(entry.get("node") is not None and
                                    names[entry["node"]] == bone
                                    for bone, entry in bones.items())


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


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    if not (ROOT / "dist" / "engine" / exe("vrma_export")).is_file():
        print("  skipped: the installed engine has no vrma_export (run build.cmd)")
        return 0
    if not PREDICTION.is_file():
        print(f"  skipped: the recorded prediction is absent ({PREDICTION})")
        return 0

    room = Path(tempfile.mkdtemp(prefix="npzroute_"))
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

            status, _ = call("GET", "/api/projects/demo/vrma")
            early = status == 404
            ok.append(early)
            print(f"  a project with no archive reports 404 -> {'OK' if early else 'FAIL'}")

            status, refused = call("POST", "/api/projects/demo/vrma", {})
            told = status == 400 and "prediction" in (refused.get("error") or "").lower()
            ok.append(told)
            print(f"  a project with no prediction is refused ({status}) -> "
                  f"{'OK' if told else 'FAIL'}")

            shutil.copyfile(PREDICTION, project / "flow_prediction.npz")
            status, receipt = call("POST", "/api/projects/demo/vrma", {})
            left = project / "motion.vrma"
            wrote = status == 200 and bool(receipt.get("vrma_stat")) and left.is_file()
            ok.append(wrote)
            print(f"  exporting writes motion.vrma ({status}, {receipt.get('vrma_stat')}) -> "
                  f"{'OK' if wrote else 'FAIL'}")
            if wrote:
                shaped = gltf_shape(left)
                ok.append(shaped)
                print(f"  the file parses as glTF with the humanoid extension -> "
                      f"{'OK' if shaped else 'FAIL'}")

            status, fresh = call("GET", "/api/projects/demo/vrma")
            tracked = (status == 200 and fresh.get("exists") is True
                       and fresh.get("stale") is False
                       and set(fresh.get("inputs") or {}) == {"prediction"})
            ok.append(tracked)
            print(f"  the receipt names its input {sorted(fresh.get('inputs') or {})} -> "
                  f"{'OK' if tracked else 'FAIL'}")

            kept = (project / "flow_prediction.npz").read_bytes()
            (project / "flow_prediction.npz").write_bytes(kept + b"\n")
            status, moved = call("GET", "/api/projects/demo/vrma")
            caught = status == 200 and moved.get("stale") is True
            ok.append(caught)
            print(f"  a re-decoded prediction makes it stale -> {'OK' if caught else 'FAIL'}")
            (project / "flow_prediction.npz").write_bytes(kept)

            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/projects/demo/motion.vrma",
                    timeout=60) as reply:
                served = reply.read()
            same = served == (project / "motion.vrma").read_bytes()
            ok.append(same)
            print(f"  GET motion.vrma serves the file, {len(served)} bytes -> "
                  f"{'OK' if same else 'FAIL'}")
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
