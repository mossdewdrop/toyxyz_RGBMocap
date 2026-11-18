"""Check the packaged application actually runs a chain, not just that it is laid out.

`check_deploy` proves the install has the right files; this drives the installed
server and the installed stage tools over a short clip, in a throwaway root so the
install itself is not touched. It is what catches a wrong `engine/` resolution that
only bites the shipped build.

usage: check.cmd check_dist_flow_cpp.py
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "dist"
SERVER = DIST / "bin" / "mocap_server.exe"
ENGINE = DIST / "engine"
FIXTURE = ROOT / "projects" / "_native_sam_test" / "person_001"


def call(port: int, method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def main() -> int:
    if not SERVER.is_file() or not (ENGINE / "people_stage.exe").is_file():
        print("  skipped: the install is not built")
        return 0
    if not (FIXTURE / "input.mp4").is_file():
        print("  skipped: the recorded clip is missing")
        return 0
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = Path(tempfile.mkdtemp(prefix="dist_flow_"))
    project = root / "projects" / "clip"
    shutil.copytree(FIXTURE, project)
    shutil.copytree(DIST / "web", root / "web")
    for name in ("models", "data"):
        if (DIST / name).is_dir():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(root / name),
                            str(DIST / name)], capture_output=True)

    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root),
                               "--tools", str(ENGINE) + "/"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)

        status, job = call(port, "POST", "/api/jobs", {"project": "clip", "from": "people"})
        if status != 202:
            print(f"  job refused: {status} {job}")
            return 1
        started = time.monotonic()
        state = "queued"
        detail = {}
        while time.monotonic() - started < 900:
            _, detail = call(port, "GET", f"/api/jobs/{job['id']}")
            state = detail.get("state", "queued")
            if state in ("finished", "failed", "cancelled"):
                break
            time.sleep(2)
        finished = state == "finished"
        ok.append(finished)
        print(f"  packaged chain: {state} in {time.monotonic() - started:.0f}s -> "
              f"{'OK' if finished else 'FAIL'}")
        if not finished:
            tail = (detail.get("log") or detail.get("tail") or "")
            print(f"  log tail: {str(tail)[-600:]}")

        wanted = ["motion.bvh", "motion.fbx", "motion_mesh.json", "motion_vertices.f32",
                  "corrected_initial.npz", "flow_prediction.npz"]
        missing = [name for name in wanted if not (project / name).is_file()]
        delivered = finished and not missing
        ok.append(delivered)
        print(f"  artifacts: {len(wanted) - len(missing)}/{len(wanted)}"
              f"{'' if not missing else ' missing ' + ','.join(missing)} -> "
              f"{'OK' if delivered else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
