"""Check that cancelling a running job stops it and leaves the machine usable.

`check_jobs` cancels a queued job. This cancels one while a stage is working, which
is the path that has to kill the stage and the model services it owns: a stop that
leaves them resident holds VRAM and the next run competes with it. The follow-up
short job proves the engine still starts cleanly.

usage: check.cmd check_cancel_cpp.py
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
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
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


def wait_for(port: int, job_id: str, states: tuple, limit: float) -> tuple:
    started = time.monotonic()
    detail = {}
    while time.monotonic() - started < limit:
        _, detail = call(port, "GET", f"/api/jobs/{job_id}")
        if detail.get("state") in states:
            return detail.get("state"), time.monotonic() - started, detail
        time.sleep(0.5)
    return "timeout", time.monotonic() - started, detail


def main() -> int:
    if not SERVER.is_file() or not (FIXTURE / "input.mp4").is_file():
        print("  skipped: the server or the recorded clip is missing")
        return 0
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = Path(tempfile.mkdtemp(prefix="cancel_root_"))
    project = root / "projects" / "clip"
    shutil.copytree(FIXTURE, project)
    shutil.copytree(ROOT / "web", root / "web")
    for name in ("models", "data"):
        subprocess.run(["cmd", "/c", "mklink", "/J", str(root / name), str(ROOT / name)],
                       capture_output=True)

    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)

        _, job = call(port, "POST", "/api/jobs", {"project": "clip", "from": "people"})
        state, waited, _ = wait_for(port, job["id"], ("running", "finished", "failed"), 120)
        started = state == "running"
        ok.append(started)
        print(f"  job started: {state} after {waited:.0f}s -> "
              f"{'OK' if started else 'FAIL'}")
        if not started:
            return 1

        # Let the stage settle into real work before interrupting it.
        time.sleep(3)
        _, answer = call(port, "POST", f"/api/jobs/{job['id']}/cancel")
        asked = answer.get("state") in ("cancelled", "running", "queued")
        state, waited, detail = wait_for(port, job["id"], ("cancelled", "finished", "failed"), 90)
        stopped = state == "cancelled" and waited < 60
        ok.append(asked and stopped)
        print(f"  cancelled: {state} after {waited:.1f}s -> "
              f"{'OK' if asked and stopped else 'FAIL'}")

        # The engine has to be usable right after: a short job must still finish.
        _, again = call(port, "POST", "/api/jobs", {"project": "clip", "from": "detect"})
        state, waited, _ = wait_for(port, again["id"], ("finished", "failed", "cancelled"), 300)
        usable = state == "finished"
        ok.append(usable)
        print(f"  next job after cancel: {state} after {waited:.0f}s -> "
              f"{'OK' if usable else 'FAIL'}")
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
