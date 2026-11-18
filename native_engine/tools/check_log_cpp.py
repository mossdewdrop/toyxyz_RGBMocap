"""Check the run-log endpoint and the failure reason in the project listing.

The stage panel shows what a stage printed and why it failed, so the log tail has
to be bounded and the failure text has to survive the listing.

usage: check.cmd check_log_cpp.py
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

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8868
LINES = [f"line {index}" for index in range(1, 11)]


def call(path: str):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=10) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="log_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps(
        {"frames": 12, "fps": 30.0,
         "stages": {"people": {"status": "complete", "elapsed": 1.5},
                    "correct": {"status": "failed", "elapsed": 0.2,
                                "error": "correct stage failed"}}}), encoding="utf-8")
    (project / ".job.log").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (root / "projects" / "bare").mkdir(parents=True)
    (root / "projects" / "bare" / "project.json").write_text(json.dumps({"frames": 12}),
                                                           encoding="utf-8")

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

        status, body = call("/api/projects/demo/log")
        whole = status == 200 and body.get("lines") == LINES
        ok.append(whole)
        print(f"  whole log: status={status} lines={len(body.get('lines', []))} -> "
              f"{'OK' if whole else 'FAIL'}")

        status, body = call("/api/projects/demo/log?lines=3")
        tail = status == 200 and body.get("lines") == LINES[-3:]
        ok.append(tail)
        print(f"  tail: status={status} lines={body.get('lines')} -> "
              f"{'OK' if tail else 'FAIL'}")

        status, body = call("/api/projects/demo/log?lines=9999")
        capped = status == 200 and body.get("lines") == LINES
        ok.append(capped)
        print(f"  oversized ask: status={status} lines={len(body.get('lines', []))} -> "
              f"{'OK' if capped else 'FAIL'}")

        status, body = call("/api/projects/demo/log?lines=abc")
        fallback = status == 200 and body.get("lines") == LINES
        ok.append(fallback)
        print(f"  bad ask: status={status} lines={len(body.get('lines', []))} -> "
              f"{'OK' if fallback else 'FAIL'}")

        status, _ = call("/api/projects/bare/log")
        ok.append(status == 404)
        print(f"  no log: {status} -> {'OK' if status == 404 else 'FAIL'}")

        status, _ = call("/api/projects/nope/log")
        ok.append(status == 404)
        print(f"  missing project: {status} -> {'OK' if status == 404 else 'FAIL'}")

        # The listing carries the reason a stage failed, not just its status.
        status, projects = call("/api/projects")
        listed = next((entry for entry in projects if entry.get("id") == "demo"), {})
        summary = listed.get("stages", {})
        reasons = (status == 200
                   and summary.get("correct", {}).get("error") == "correct stage failed"
                   and summary.get("people", {}).get("status") == "complete"
                   and "error" not in summary.get("people", {}))
        ok.append(reasons)
        print(f"  failure reason in listing: {summary.get('correct')} -> "
              f"{'OK' if reasons else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
