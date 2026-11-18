"""Check that the source clip is served, and that byte ranges work.

The viewer plays `input.mp4` next to the motion, so the browser seeks with Range
requests. This drives the route with and without a range and compares the bytes
with the file on disk.

usage: check.cmd check_clip_cpp.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8867
CLIP = bytes(range(256)) * 40  # 10 240 bytes, so ranges are easy to check


def fetch(path: str, headers: dict | None = None):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, dict(reply.headers), reply.read()
    except urllib.error.HTTPError as failure:
        return failure.code, dict(failure.headers), failure.read()


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="clip_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps(
        {"frames": 12, "fps": 30.0, "width": 640, "height": 360}), encoding="utf-8")
    (project / "input.mp4").write_bytes(CLIP)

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

        status, headers, body = fetch("/api/projects/demo/input.mp4")
        whole = (status == 200 and body == CLIP
                 and headers.get("Content-Type", "").startswith("video/mp4")
                 and headers.get("Accept-Ranges") == "bytes")
        ok.append(whole)
        print(f"  whole clip: status={status} bytes={len(body)} -> "
              f"{'OK' if whole else 'FAIL'}")

        status, headers, body = fetch("/api/projects/demo/input.mp4",
                                      {"Range": "bytes=100-199"})
        middle = (status == 206 and body == CLIP[100:200]
                  and headers.get("Content-Range") == f"bytes 100-199/{len(CLIP)}")
        ok.append(middle)
        print(f"  middle range: status={status} bytes={len(body)} "
              f"range={headers.get('Content-Range')} -> {'OK' if middle else 'FAIL'}")

        status, headers, body = fetch("/api/projects/demo/input.mp4",
                                      {"Range": "bytes=-64"})
        suffix = status == 206 and body == CLIP[-64:]
        ok.append(suffix)
        print(f"  suffix range: status={status} bytes={len(body)} -> "
              f"{'OK' if suffix else 'FAIL'}")

        status, headers, body = fetch("/api/projects/demo/input.mp4",
                                      {"Range": "bytes=9000-"})
        open_ended = (status == 206 and body == CLIP[9000:]
                      and headers.get("Content-Range") ==
                      f"bytes 9000-{len(CLIP) - 1}/{len(CLIP)}")
        ok.append(open_ended)
        print(f"  open range: status={status} bytes={len(body)} -> "
              f"{'OK' if open_ended else 'FAIL'}")

        status, _, _ = fetch("/api/projects/demo/input.mp4", {"Range": "bytes=999999-"})
        ok.append(status == 416)
        print(f"  past the end: {status} -> {'OK' if status == 416 else 'FAIL'}")

        status, _, _ = fetch("/api/projects/nope/input.mp4")
        ok.append(status == 404)
        print(f"  missing project: {status} -> {'OK' if status == 404 else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
