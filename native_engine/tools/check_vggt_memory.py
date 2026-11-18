"""Measure what the VGGT service costs in RAM/commit while it loads.

The camera stage was stopped by the app's commit-headroom guard, not by a VRAM
shortage, so this records the process footprint before and after the graph loads.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mocap import native_vggt
MODEL = native_vggt.resolve()[1]
EXE = ROOT / "native_engine" / "gpu_run" / "vggt_service.exe"
LOG = ROOT / "native_engine" / "data" / "vggt_memory.log"
GIB = 1024 ** 3


def snapshot(process) -> str:
    import psutil

    info = process.memory_info()
    return "private %.2f GiB  working-set %.2f GiB" % (
        info.private / GIB, info.rss / GIB)


def main() -> int:
    import psutil

    sys.path.insert(0, str(ROOT))
    from mocap.native_vggt import _dll_path

    environment = dict(os.environ)
    environment["PATH"] = _dll_path(EXE)
    with LOG.open("wb") as handle:
        process = subprocess.Popen([str(EXE), "--model", str(MODEL)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=handle, env=environment)
        handle.flush()
        watched = psutil.Process(process.pid)
        try:
            print("at spawn      ", snapshot(watched), flush=True)
            deadline = time.time() + 300
            ready = False
            while time.time() < deadline:
                time.sleep(2)
                text = LOG.read_text(errors="replace")
                if "ready" in text or "error" in text:
                    ready = "ready" in text
                    break
                print("loading...    ", snapshot(watched), flush=True)
            print("after load    ", snapshot(watched), "ready" if ready else "NOT READY", flush=True)
            system = psutil.virtual_memory()
            print("system available %.2f GiB of %.2f GiB" % (system.available / GIB,
                                                            system.total / GIB), flush=True)
            if not ready:
                print(LOG.read_text(errors="replace")[-400:], flush=True)
                return 1
        finally:
            try:
                process.stdin.write((0).to_bytes(4, "little"))
                process.stdin.flush()
            except OSError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
    print("service exited", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
