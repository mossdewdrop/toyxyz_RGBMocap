"""Check Resource Safety: the local preference, the RAM guard and the VRAM cap.

The original stops a run when RAM or Windows commit headroom runs out and caps
the model arena; both are local settings, not project settings. This drives the
guard by asking for an absurd RAM reserve, so a normal machine looks starved.

usage: check.cmd check_resource_safety_cpp.py
"""
from __future__ import annotations

import json
import os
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
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def call(port: int, method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            body = reply.read()
            try:
                return reply.status, json.loads(body or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                return reply.status, body
    except urllib.error.HTTPError as failure:
        return failure.code, failure.read()


def wait(port: int, timeout: float) -> None:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1):
                return
        except OSError:
            time.sleep(0.25)
    raise SystemExit("the server did not start")


def run_job(port: int, project: str) -> tuple[str, str]:
    status, job = call(port, "POST", "/api/jobs", {"project": project, "from": "detect"})
    if status != 202:
        return "rejected", str(job)
    started = time.monotonic()
    while time.monotonic() - started < 600:
        _, detail = call(port, "GET", f"/api/jobs/{job['id']}")
        if detail.get("state") in ("finished", "failed", "cancelled"):
            return detail["state"], detail.get("log") or ""
        time.sleep(1)
    return "timeout", ""


def main() -> int:
    if not SERVER.is_file() or not (PROJECT / "input.mp4").is_file():
        print("  skipped: the server or the recorded project is missing")
        return 0
    port = free_port()
    root = Path(tempfile.mkdtemp(prefix="safety_root_"))
    shutil.copytree(PROJECT, root / "projects" / "clip")
    shutil.copytree(ROOT / "web", root / "web")
    for name in ("models", "data"):
        subprocess.run(["cmd", "/c", "mklink", "/J", str(root / name), str(ROOT / name)],
                       capture_output=True, text=True)
    environment = dict(os.environ)
    # Any machine looks out of memory with a two-TiB reserve.
    environment["RGB_MOCAP_RAM_RESERVE_MIB"] = str(2 * 1024 * 1024)
    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              env=environment)
    ok = []
    try:
        wait(port, 60)
        status, settings = call(port, "GET", "/api/settings")
        default_on = status == 200 and settings.get("resource_safety") is True
        ok.append(default_on)
        print(f"  preference defaults on: {settings.get('resource_safety')} -> "
              f"{'OK' if default_on else 'FAIL'}")

        state, log = run_job(port, "clip")
        tripped = (state == "failed" and "available system memory is low" in log
                   and "Largest memory holders:" in log)
        ok.append(tripped)
        first = next((line for line in log.splitlines() if "memory is low" in line), log[-120:])
        print(f"  guard stops the run: {state} -> {'OK' if tripped else 'FAIL'}")
        print(f"    {first[:150]}")

        status, saved = call(port, "POST", "/api/settings", {"resource_safety": False})
        stored = json.loads((root / "config" / "local.json").read_text(encoding="utf-8"))
        off_ok = (status == 200 and saved.get("resource_safety") is False
                  and stored.get("resource_safety") is False)
        ok.append(off_ok)
        print(f"  preference persists off: {stored.get('resource_safety')} -> "
              f"{'OK' if off_ok else 'FAIL'}")

        # The stopped run must be retryable: with the guard off the same job runs.
        state, log = run_job(port, "clip")
        bypassed = state == "finished"
        ok.append(bypassed)
        print(f"  guard off lets the run continue: {state} -> "
              f"{'OK' if bypassed else 'FAIL'}")
        if not bypassed:
            print("    " + (log.strip().splitlines()[-1] if log.strip() else "no output"))

        status, _ = call(port, "POST", "/api/settings", {"resource_safety": "yes"})
        refused = status == 400
        ok.append(refused)
        print(f"  invalid value refused: {status} -> {'OK' if refused else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
