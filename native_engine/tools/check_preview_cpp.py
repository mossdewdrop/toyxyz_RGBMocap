"""Check the preview route: composed frames in, an MP4 out and served.

The page posts one frame per request; the last one asks the server to encode the
staging file with `preview_encode`. This drives that conversation directly and
decodes the result back, so a broken route, geometry check or encoder spawn shows
up here rather than in the browser.

usage: check.cmd check_preview_cpp.py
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
DECODE = ROOT / "native_engine" / "build_gpu" / "Release" / "video_probe.exe"
PORT = 8873
WIDTH, HEIGHT, COUNT = 64, 48, 6


def post(path: str, body: bytes):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=body, method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def get(path: str):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=30) as reply:
            return reply.status, reply.headers.get("Content-Type", ""), reply.read()
    except urllib.error.HTTPError as failure:
        return failure.code, failure.headers.get("Content-Type", ""), failure.read()


def frame(index: int) -> bytes:
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[:, :, 0] = 40 + index * 25
    image[:, :, 1] = np.linspace(0, 255, WIDTH, dtype=np.uint8)[None, :]
    image[:, :, 2] = np.linspace(0, 255, HEIGHT, dtype=np.uint8)[:, None]
    return image.tobytes()


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: mocap_server is not built")
        return 0
    root = Path(tempfile.mkdtemp(prefix="preview_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "project.json").write_text(
        json.dumps({"fps": 30.0, "frames": COUNT, "width": 640, "height": 360,
                    "pipeline": {"model": "flowhmr"}}), encoding="utf-8")

    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.25)

        progress = []
        document = {}
        for index in range(COUNT):
            query = (f"/api/projects/demo/preview?width={WIDTH}&height={HEIGHT}"
                     f"&frame={index}&total={COUNT}&fps_milli=30000")
            status, document = post(query, frame(index))
            progress.append(status)
        encoded = (all(status == 200 for status in progress)
                   and document.get("file") == "preview.mp4"
                   and document.get("frames") == COUNT)
        ok.append(encoded)
        print(f"  frames accepted: {progress} last={document.get('file')} -> "
              f"{'OK' if encoded else 'FAIL'}")

        target = project / "preview.mp4"
        written = target.is_file() and target.stat().st_size > 1000
        ok.append(written)
        print(f"  encoded file: {target.stat().st_size if target.is_file() else 0} bytes -> "
              f"{'OK' if written else 'FAIL'}")

        status, content_type, payload = get("/api/projects/demo/preview.mp4")
        served = status == 200 and content_type.startswith("video/mp4") and len(payload) > 1000
        ok.append(served)
        print(f"  served: status={status} type={content_type} bytes={len(payload)} -> "
              f"{'OK' if served else 'FAIL'}")

        staged = project / ".preview.rgb"
        ok.append(not staged.exists())
        print(f"  staging file removed: {not staged.exists()}")

        if written:
            decoded_path = root / "decoded.npz"
            result = subprocess.run([str(DECODE), str(target), "--first", "0",
                                     "--count", str(COUNT), "--out", str(decoded_path)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                ok.append(False)
                print(f"  decode failed: {result.stderr.strip()[:200]}")
            else:
                decoded = np.load(decoded_path)["frames"]
                source = np.stack([np.frombuffer(frame(i), np.uint8).reshape(HEIGHT, WIDTH, 3)
                                   for i in range(COUNT)])
                shape_ok = decoded.shape == source.shape
                difference = float(np.abs(decoded.astype(int) - source.astype(int)).mean()) \
                    if shape_ok else 99.0
                pixels_ok = shape_ok and difference <= 8.0
                ok.append(pixels_ok)
                print(f"  decoded {decoded.shape} mean|diff|={difference:.2f} -> "
                      f"{'OK' if pixels_ok else 'FAIL'}")

        guards = [
            post(f"/api/projects/demo/preview?width=65&height={HEIGHT}&frame=0&total=1",
                 frame(0))[0],
            post(f"/api/projects/demo/preview?width={WIDTH}&height={HEIGHT}&frame=0&total=1",
                 b"short")[0],
            post("/api/projects/nope/preview?width=64&height=48&frame=0&total=1", frame(0))[0],
        ]
        guard_ok = guards == [400, 400, 404]
        ok.append(guard_ok)
        print(f"  guards (odd size, short body, missing project): {guards} -> "
              f"{'OK' if guard_ok else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
