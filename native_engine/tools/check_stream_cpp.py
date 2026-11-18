"""Check that media responses are streamed instead of buffered.

`file_response` used to read the whole file (or range) into memory and only then
hand it to the socket, so a 2 GB export cost 2 GB of RAM per request and the first
byte only left after the last one had been read. Now the range is resolved, the
file is opened with a sequential hint, and the writer sends 256 KiB chunks. The
same response also carries an ETag, answers a matching If-None-Match with 304, and
ignores a range whose If-Range names another version.

usage: check.cmd check_stream_cpp.py
"""
from __future__ import annotations

import ctypes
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
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
# A file large enough that buffering it would be obvious, small enough to write.
BIG = 512 * 1024 * 1024
BLOCK = bytes(range(256)) * 4096  # 1 MiB, so an offset maps back to one byte


def expected(offset: int, count: int) -> bytes:
    first = offset % len(BLOCK)
    span = first + count
    if span <= len(BLOCK):
        return BLOCK[first:span]
    return (BLOCK[first:] + BLOCK)[:count]


def working_set(pid: int) -> int:
    if sys.platform != "win32":
        return 0

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb):
            return 0
        return int(counters.WorkingSetSize)
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def request(port: int, path: str, headers: dict | None = None, method: str = "GET"):
    call = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                  headers=headers or {})
    try:
        with urllib.request.urlopen(call, timeout=120) as reply:
            return reply.status, dict(reply.headers), reply.read()
    except urllib.error.HTTPError as failure:
        return failure.code, dict(failure.headers), failure.read()


def scratch() -> Path:
    """A work directory on a drive that has room for the fixture.

    The system temp directory is often the small system drive; half a gigabyte of
    test data belongs beside the tree, or wherever the caller says.
    """
    override = os.environ.get("MOCAP_CHECK_TEMP")
    base = Path(override) if override else ROOT / ".tmp"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="stream_root_", dir=str(base)))


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = scratch()
    project = root / "projects" / "big"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"frames": 1, "fps": 30, "width": 2,
                                                      "height": 2}), encoding="utf-8")
    with open(project / "motion_vertices.f32", "wb") as handle:
        block = BLOCK
        for _ in range(BIG // len(block)):
            handle.write(block)
    shutil.copytree(ROOT / "web", root / "web")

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

        path = "/api/projects/big/motion_vertices.f32"
        status, headers, body = request(port, path, method="HEAD")
        head_ok = (status == 200 and int(headers.get("Content-Length", -1)) == BIG
                   and body == b"" and headers.get("Accept-Ranges") == "bytes")
        ok.append(head_ok)
        print(f"  HEAD: status={status} length={headers.get('Content-Length')} "
              f"body={len(body)} -> {'OK' if head_ok else 'FAIL'}")

        # The head has to leave before the body is read; the old code read all of it
        # first, which is measurable as a late first byte.
        with socket.create_connection(("127.0.0.1", port), timeout=120) as raw:
            started = time.monotonic()
            raw.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        f"Connection: close\r\n\r\n".encode())
            first = raw.recv(1)
            first_byte = time.monotonic() - started
            raw.close()
        fast = bool(first) and first_byte < 0.25
        ok.append(fast)
        print(f"  first byte: {first_byte * 1000:.0f} ms -> {'OK' if fast else 'FAIL'}")

        before = working_set(server.pid)
        status, headers, body = request(port, path)
        after = working_set(server.pid)
        growth = max(0, after - before)
        whole_ok = (status == 200 and len(body) == BIG and body[:16] == expected(0, 16)
                    and body[-16:] == expected(BIG - 16, 16) and growth < 64 * 1024 * 1024)
        ok.append(whole_ok)
        print(f"  whole file: status={status} bytes={len(body)} "
              f"rss+={growth / 1048576:.1f} MiB -> {'OK' if whole_ok else 'FAIL'}")

        status, headers, body = request(port, path, {"Range": "bytes=1048576-1048600"})
        ranged_ok = (status == 206 and body == expected(1048576, 25)
                     and headers.get("Content-Range") == f"bytes 1048576-1048600/{BIG}")
        ok.append(ranged_ok)
        print(f"  range: status={status} bytes={len(body)} "
              f"range={headers.get('Content-Range')} -> {'OK' if ranged_ok else 'FAIL'}")

        tag = headers.get("ETag") or ""
        status, headers, body = request(port, path, {"If-None-Match": tag})
        cached_ok = bool(tag) and status == 304 and body == b""
        ok.append(cached_ok)
        print(f"  If-None-Match: etag={tag} status={status} bytes={len(body)} -> "
              f"{'OK' if cached_ok else 'FAIL'}")

        status, headers, body = request(port, path,
                                        {"Range": "bytes=0-99", "If-Range": '"stale"'})
        stale_ok = status == 200 and len(body) == BIG
        ok.append(stale_ok)
        print(f"  stale If-Range: status={status} bytes={len(body)} -> "
              f"{'OK' if stale_ok else 'FAIL'}")

        # A client that leaves in the middle must stop the reads, not the server.
        with socket.create_connection(("127.0.0.1", port), timeout=120) as raw:
            raw.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        f"Connection: close\r\n\r\n".encode())
            raw.recv(64 * 1024)
        time.sleep(0.5)
        alive = False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2)
            alive = True
        except OSError:
            alive = False
        ok.append(alive)
        print(f"  aborted download: server alive={alive} -> {'OK' if alive else 'FAIL'}")

        # A preview that is still being written has not published its name.
        (project / "preview.partial.mp4").write_bytes(b"partial")
        status, _, _ = request(port, "/api/projects/big/preview.mp4")
        writing_ok = status == 409
        ok.append(writing_ok)
        print(f"  preview while writing: status={status} -> {'OK' if writing_ok else 'FAIL'}")
        (project / "preview.partial.mp4").unlink()
        status, _, _ = request(port, "/api/projects/big/preview.mp4")
        missing_ok = status == 404
        ok.append(missing_ok)
        print(f"  preview after: status={status} -> {'OK' if missing_ok else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(root, ignore_errors=True)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
