"""Check job cancellation and project retirement against the running server.

The stage executables are replaced by `project_probe`, which waits when it is
called with `--project`; that keeps the test independent of the GPU services.

usage: runtime/python.exe native_engine/tools/check_jobs_cpp.py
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

from runtime_names import exe

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "project_probe.exe"
PORT = 8863


def call(method: str, path: str, payload=None, timeout: float = 10.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def fixture(root: Path) -> None:
    shutil.copytree(ROOT / "web", root / "web")
    tools = root / "native_engine" / "gpu_run"
    tools.mkdir(parents=True)
    shutil.copy2(PROBE, tools / exe("people_stage"))
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "input.mp4").write_bytes(b"clip" * 64)
    (project / "project.json").write_text(json.dumps(
        {"frames": 12, "fps": 30.0, "width": 640, "height": 360,
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="jobs_root_"))
    fixture(root)
    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                            timeout=1) as reply:
                    if Path(json.loads(reply.read())["root"]).resolve() != root.resolve():
                        raise SystemExit(f"port {PORT} is held by another server")
                break
            except OSError:
                time.sleep(0.25)

        status, job = call("POST", "/api/jobs", {"project": "demo"})
        started = status == 202 and job.get("state") in ("running", "queued")
        if started:
            for _ in range(40):
                time.sleep(0.1)
                _, detail = call("GET", f"/api/jobs/{job['id']}")
                if detail.get("state") == "running":
                    break
        ok.append(started)
        print(f"  start: status={status} state={job.get('state')} -> "
              f"{'OK' if started else 'FAIL'}")

        # One chain at a time: a second job waits, and its project cannot be
        # retired while it is queued.
        second = root / "projects" / "other"
        second.mkdir(parents=True)
        (second / "project.json").write_text(json.dumps(
            {"frames": 12, "fps": 30.0, "width": 640, "height": 360}), encoding="utf-8")
        status, queued = call("POST", "/api/jobs", {"project": "other"})
        waiting = status == 202 and queued.get("state") == "queued"
        ok.append(waiting)
        print(f"  second job: status={status} state={queued.get('state')} -> "
              f"{'OK' if waiting else 'FAIL'}")

        blocked_queued, _ = call("DELETE", "/api/projects/other")
        ok.append(blocked_queued == 409)
        print(f"  delete while queued: {blocked_queued} -> "
              f"{'OK' if blocked_queued == 409 else 'FAIL'}")

        _, cancelled_queued = call("POST", f"/api/jobs/{queued['id']}/cancel")
        dropped = cancelled_queued.get("state") == "cancelled"
        ok.append(dropped)
        print(f"  cancel queued: {cancelled_queued.get('state')} -> "
              f"{'OK' if dropped else 'FAIL'}")

        # A project with a running job may not be retired.
        blocked, _ = call("DELETE", "/api/projects/demo")
        ok.append(blocked == 409)
        print(f"  delete while running: {blocked} -> {'OK' if blocked == 409 else 'FAIL'}")

        missing, _ = call("POST", "/api/jobs/nope/cancel")
        ok.append(missing == 404)
        print(f"  cancel unknown job: {missing} -> {'OK' if missing == 404 else 'FAIL'}")

        time.sleep(0.5)
        status, cancelled = call("POST", f"/api/jobs/{job['id']}/cancel")
        settled = "running"
        for _ in range(40):
            time.sleep(0.25)
            _, detail = call("GET", f"/api/jobs/{job['id']}")
            settled = detail.get("state")
            if settled != "running":
                break
        stopped = status == 200 and settled == "cancelled"
        ok.append(stopped)
        print(f"  cancel: status={status} state={settled} -> {'OK' if stopped else 'FAIL'}")

        stages = json.loads((root / "projects" / "demo" / "project.json").read_text(
            encoding="utf-8")).get("stages", {})
        recorded = stages.get("people", {}).get("status") == "cancelled"
        ok.append(recorded)
        print(f"  stage record: {stages.get('people')} -> {'OK' if recorded else 'FAIL'}")

        status, removed = call("DELETE", "/api/projects/demo")
        trashed = status == 200 and not (root / "projects" / "demo").exists()
        if trashed:
            trashed = Path(removed.get("trash", "")).is_dir()
        ok.append(trashed)
        print(f"  delete: status={status} moved={trashed} -> {'OK' if trashed else 'FAIL'}")

        again, _ = call("DELETE", "/api/projects/demo")
        forbidden, _ = call("DELETE", "/api/projects/..%2Fsecret")
        guards = again == 404 and forbidden in (403, 404)
        ok.append(guards)
        print(f"  delete guards: missing={again} escaping={forbidden} -> "
              f"{'OK' if guards else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
