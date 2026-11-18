"""Upload a clip to the running server and check the project it creates.

The body is streamed to disk rather than buffered, so the clip used here is
larger than the server's in-memory request bound. It is generated with ffmpeg so
the check does not depend on a recorded sample.

usage: check.cmd check_upload_cpp.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8847
CLIP_NAME = "上传测试 clip.mp4"


def post(port: int, name: str, body: bytes, source: str = CLIP_NAME) -> tuple[int, dict]:
    query = (f"http://127.0.0.1:{port}/api/projects?name={name}"
             f"&source={urllib.parse.quote(source)}")
    request = urllib.request.Request(
        query, data=body, method="POST",
        headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_clip(work: Path) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    clip = work / "clip.mp4"
    result = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=320x180:rate=30:duration=2",
         "-pix_fmt", "yuv420p", "-c:v", "libx264", "-y", str(clip)],
        capture_output=True, text=True)
    return clip if result.returncode == 0 and clip.is_file() else None


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="upload_work_"))
    clip = make_clip(work)
    if clip is None:
        print("  ffmpeg is not available: skipped")
        return 0
    root = Path(tempfile.mkdtemp(prefix="upload_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    (root / "projects").mkdir(parents=True)
    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                            timeout=1) as reply:
                    health = json.loads(reply.read())
                # Refuse to talk to a stale server that already owns this port.
                if Path(health.get("root", "")).resolve() != root.resolve():
                    raise SystemExit(f"port {PORT} is held by {health.get('root')}")
                break
            except OSError:
                time.sleep(0.25)

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=2) as reply:
                json.loads(reply.read())
        except OSError as problem:
            raise SystemExit(f"the server did not answer on port {PORT}: {problem}")

        body = clip.read_bytes()
        print(f"  clip: {len(body)} bytes")
        status, project = post(PORT, "upload_test", body)
        metadata_ok = (status == 201 and project.get("width") == 320
                       and project.get("height") == 180
                       and abs(float(project.get("fps", 0)) - 30.0) < 1e-3
                       and int(project.get("frames", 0)) >= 50
                       and project.get("name") == CLIP_NAME)
        ok.append(metadata_ok)
        print(f"  upload: status={status} frames={project.get('frames')} "
              f"size={project.get('width')}x{project.get('height')} "
              f"name={project.get('name')!r} -> {'OK' if metadata_ok else 'FAIL'}")

        stored = root / "projects" / "upload_test" / "input.mp4"
        stored_ok = (stored.is_file() and stored.stat().st_size == len(body)
                     and digest(stored) == digest(clip))
        ok.append(stored_ok)
        print(f"  stored clip: bytes={stored.stat().st_size if stored.is_file() else 0} "
              f"identical={stored_ok} -> {'OK' if stored_ok else 'FAIL'}")

        manifest = root / "projects" / "upload_test" / "project.json"
        manifest_ok = manifest.is_file() and json.loads(
            manifest.read_text(encoding="utf-8")).get("pipeline", {}).get("model") == "flowhmr"
        ok.append(manifest_ok)
        print(f"  manifest: {manifest_ok} -> {'OK' if manifest_ok else 'FAIL'}")

        duplicate, _ = post(PORT, "upload_test", body)
        bad_name, _ = post(PORT, "Bad.Name", body)
        empty, _ = post(PORT, "empty_test", b"")
        guards_ok = duplicate == 409 and bad_name == 400 and empty == 400
        ok.append(guards_ok)
        print(f"  guards: duplicate={duplicate} bad_name={bad_name} empty={empty} "
              f"-> {'OK' if guards_ok else 'FAIL'}")

        # The page retries a name clash with a suffixed slug, so that has to work.
        status, second = post(PORT, "upload_test-2", body)
        retry_ok = status == 201 and second.get("id") == "upload_test-2"
        ok.append(retry_ok)
        print(f"  suffixed retry: status={status} id={second.get('id')} -> "
              f"{'OK' if retry_ok else 'FAIL'}")

        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/projects", timeout=5) as reply:
            listing = json.loads(reply.read()) or []
        listed = [entry for entry in listing if entry.get("id") == "upload_test"]
        listing_ok = (len(listed) == 1 and listed[0].get("has_motion") is False
                      and listed[0].get("frames") == project.get("frames"))
        ok.append(listing_ok)
        print(f"  listing: {listed[0].get('frames') if listed else None} frames "
              f"-> {'OK' if listing_ok else 'FAIL'}")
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
