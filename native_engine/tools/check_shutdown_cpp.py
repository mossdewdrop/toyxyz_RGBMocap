"""Check File > Exit: the page stops the local server, which ends the session.

The workspace is a browser front end over a local server the launcher starts, so
Exit asks that server to stop. The request must be answered before the process
goes away, and the port must be free afterwards.

usage: check.cmd check_shutdown_cpp.py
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


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is missing")
        return 0
    port = free_port()
    root = Path(tempfile.mkdtemp(prefix="shutdown_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    process = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health",
                                            timeout=1) as reply:
                    if Path(json.loads(reply.read())["root"]).resolve() != root.resolve():
                        raise SystemExit(f"port {port} is held by another server")
                break
            except OSError:
                time.sleep(0.25)

        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown",
                                         data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as reply:
            answer = json.loads(reply.read() or b"{}")
            status = reply.status
        answered = status == 200 and answer.get("status") == "stopping"
        ok.append(answered)
        print(f"  exit answer: status={status} body={answer} -> "
              f"{'OK' if answered else 'FAIL'}")

        # The process has to end on its own, and the port with it.
        started = time.monotonic()
        code = None
        while time.monotonic() - started < 15:
            code = process.poll()
            if code is not None:
                break
            time.sleep(0.2)
        stopped = code == 0
        ok.append(stopped)
        elapsed = time.monotonic() - started
        print(f"  stopped: rc={code} in {elapsed:.1f}s -> {'OK' if stopped else 'FAIL'}")

        refused = False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2)
        except (urllib.error.URLError, ConnectionError, OSError):
            refused = True
        ok.append(refused)
        print(f"  port closed: {refused} -> {'OK' if refused else 'FAIL'}")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
