"""Check that a finished stage reports whether its result still fits the project.

Each stage records what it read (the clip and its inputs) plus the settings it ran
with. The project detail compares that key with a fresh one, so the window can say
"this result is stale" instead of trusting a status word.

usage: check.cmd check_stage_fresh_cpp.py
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
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8887


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def stage(document, name: str) -> dict:
    return (document.get("stages") or {}).get(name) or {}


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is missing")
        return 0
    root = Path(tempfile.mkdtemp(prefix="fresh_root_"))
    project = root / "projects" / "demo"
    (project / "people").mkdir(parents=True)
    (project / "input.mp4").write_bytes(b"clip" * 64)
    np.savez(project / "people" / "observations.npz",
             person=np.asarray([1], np.int64), frame=np.asarray([0], np.int64),
             boxes=np.asarray([[1.0, 2.0, 3.0, 4.0]], np.float32))
    manifest = {"frames": 4, "fps": 30.0,
                "stages": {"people": {"status": "complete", "elapsed": 1.5, "key": "stale"}}}
    (project / "project.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copytree(ROOT / "web", root / "web")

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

        status, detail = call("GET", "/api/projects/demo")
        entry = stage(detail, "people")
        current = entry.get("current") or ""
        stale = (status == 200 and entry.get("key") == "stale"
                 and entry.get("fresh") is False and len(current) == 16)
        ok.append(stale)
        print(f"  stale key: status={status} key={entry.get('key')} "
              f"current={current} fresh={entry.get('fresh')} -> "
              f"{'OK' if stale else 'FAIL'}")

        # Recording the key the server just computed makes the result current.
        manifest["stages"]["people"]["key"] = current
        (project / "project.json").write_text(json.dumps(manifest), encoding="utf-8")
        _, detail = call("GET", "/api/projects/demo")
        entry = stage(detail, "people")
        fresh = entry.get("fresh") is True
        ok.append(fresh)
        print(f"  recorded key: fresh={entry.get('fresh')} -> {'OK' if fresh else 'FAIL'}")

        # A different clip invalidates it, without anyone touching the stage.
        (project / "input.mp4").write_bytes(b"clip" * 80)
        _, detail = call("GET", "/api/projects/demo")
        entry = stage(detail, "people")
        changed = entry.get("fresh") is False and entry.get("current") != current
        ok.append(changed)
        print(f"  clip changed: fresh={entry.get('fresh')} "
              f"current={entry.get('current')} -> {'OK' if changed else 'FAIL'}")

        # Settings are part of the key: a different camera sampling is not fresh.
        manifest["stages"]["people"]["key"] = entry.get("current")
        (project / "project.json").write_text(json.dumps(manifest), encoding="utf-8")
        call("POST", "/api/projects/demo/options", {"camera_interval": 5})
        _, detail = call("GET", "/api/projects/demo")
        entry = stage(detail, "people")
        settings_changed = entry.get("fresh") is False
        ok.append(settings_changed)
        print(f"  settings changed: fresh={entry.get('fresh')} -> "
              f"{'OK' if settings_changed else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
