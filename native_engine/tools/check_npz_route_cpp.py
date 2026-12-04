"""The NPZ deliverable, through the application rather than the tool.

`POST /api/projects/<id>/npz` writes the pose archive from the project's own prediction and
leaves a receipt beside it. This drives the real server:

  * a project with no export yet is a 404, and a project with no prediction is a 400 naming
    what is missing — not an empty file;
  * exporting writes `motion.npz`, and the archive parses with the shapes the writer promises;
  * the receipt records the prediction it came from, and a re-decoded take marks the file stale;
  * `GET motion.npz` serves the bytes it wrote.

What it does not establish is whether a consumer likes the archive — `check_npz_export_cpp.py`
holds the numbers to the prediction; this holds the route to the file.

usage: check.cmd check_npz_route_cpp.py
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, fixture  # noqa: E402
from runtime_names import exe, link_tree  # noqa: E402

PREDICTION = ROOT / "projects" / "_native_sam_test" / "person_001" / "flow_prediction.npz"
PORT = 18087   # outside the ranges Windows reserves for Hyper-V on some hosts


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
    if not (ROOT / "dist" / "engine" / exe("npz_export")).is_file():
        print("  skipped: the installed engine has no npz_export (run build.cmd)")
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

            status, _ = call("GET", "/api/projects/demo/npz")
            early = status == 404
            ok.append(early)
            print(f"  a project with no archive reports 404 -> {'OK' if early else 'FAIL'}")

            status, refused = call("POST", "/api/projects/demo/npz", {})
            told = status == 400 and "prediction" in (refused.get("error") or "").lower()
            ok.append(told)
            print(f"  a project with no prediction is refused ({status}) -> "
                  f"{'OK' if told else 'FAIL'}")

            shutil.copyfile(PREDICTION, project / "flow_prediction.npz")
            status, receipt = call("POST", "/api/projects/demo/npz", {})
            left = project / "motion.npz"
            wrote = status == 200 and bool(receipt.get("npz_stat")) and left.is_file()
            ok.append(wrote)
            print(f"  exporting writes motion.npz ({status}, {receipt.get('npz_stat')}) -> "
                  f"{'OK' if wrote else 'FAIL'}")
            if wrote:
                with np.load(left) as archive:
                    with np.load(PREDICTION) as prediction:
                        frames = prediction["rot6d"].shape[1]
                        joints = prediction["rot6d"].shape[2]
                    shaped = (tuple(archive["poses"].shape) == (frames, joints, 3)
                              and tuple(archive["trans"].shape) == (frames, 3)
                              and tuple(archive["betas"].shape) == (1, 16)
                              and float(archive["fps"]) == 30.0)
                ok.append(shaped)
                print(f"  the archive parses with the promised shapes -> "
                      f"{'OK' if shaped else 'FAIL'}")

            status, fresh = call("GET", "/api/projects/demo/npz")
            tracked = (status == 200 and fresh.get("exists") is True
                       and fresh.get("stale") is False
                       and set(fresh.get("inputs") or {}) == {"prediction"})
            ok.append(tracked)
            print(f"  the receipt names its input {sorted(fresh.get('inputs') or {})} -> "
                  f"{'OK' if tracked else 'FAIL'}")

            kept = (project / "flow_prediction.npz").read_bytes()
            (project / "flow_prediction.npz").write_bytes(kept + b"\n")
            status, moved = call("GET", "/api/projects/demo/npz")
            caught = status == 200 and moved.get("stale") is True
            ok.append(caught)
            print(f"  a re-decoded prediction makes it stale -> {'OK' if caught else 'FAIL'}")
            (project / "flow_prediction.npz").write_bytes(kept)

            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/api/projects/demo/motion.npz",
                    timeout=60) as reply:
                served = reply.read()
            same = served == (project / "motion.npz").read_bytes()
            ok.append(same)
            print(f"  GET motion.npz serves the file, {len(served)} bytes -> "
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
