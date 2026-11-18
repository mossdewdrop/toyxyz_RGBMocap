"""Check the per-stage CPU budgets the services inherit.

Mirrors `mocap/compute_policy.worker_threads`: hands and refinement stay small,
everything else takes half the machine, `RGB_MOCAP_WORKER_THREADS` overrides the
default, and the result never leaves the desktop without two cores.

usage: check.cmd check_compute_policy_cpp.py
"""
from __future__ import annotations

import json
import os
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
PORT = 8888


def expected(stage: str, logical: int, override: int | None = None) -> int:
    cap = 4 if stage in ("refine", "handflow") else 16 if stage == "footmr" else 8
    default = 2 if stage == "correct" else min(cap, max(1, logical // 2))
    requested = override if override else default
    return max(1, min(requested, max(1, logical - 2)))


def settings(port: int, environment: dict | None = None):
    root = Path(tempfile.mkdtemp(prefix="policy_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    env = dict(os.environ)
    env.pop("RGB_MOCAP_WORKER_THREADS", None)
    env.update(environment or {})
    server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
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
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/settings",
                                    timeout=10) as reply:
            return json.loads(reply.read())
    finally:
        server.terminate()
        server.wait(timeout=10)
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is missing")
        return 0
    logical = os.cpu_count() or 1
    ok = []

    document = settings(PORT)
    threads = document.get("threads") or {}
    wanted = {stage: expected(stage, logical)
              for stage in ("detect", "flowhmr", "refine", "correct")}
    defaults = (threads.get("logical") == logical
                and all(threads.get(stage) == value for stage, value in wanted.items()))
    ok.append(defaults)
    print(f"  defaults: logical={threads.get('logical')} "
          f"actual={ {stage: threads.get(stage) for stage in wanted} } "
          f"expected={wanted} -> {'OK' if defaults else 'FAIL'}")

    # An operator override is used, but never the last cores of the desktop.
    document = settings(PORT + 1, {"RGB_MOCAP_WORKER_THREADS": "64"})
    threads = document.get("threads") or {}
    clamped = threads.get("refine") == expected("refine", logical, 64)
    capped = clamped and threads.get("refine") <= max(1, logical - 2)
    ok.append(capped)
    print(f"  override 64: refine={threads.get('refine')} "
          f"expected={expected('refine', logical, 64)} -> {'OK' if capped else 'FAIL'}")

    document = settings(PORT + 2, {"RGB_MOCAP_WORKER_THREADS": "1"})
    threads = document.get("threads") or {}
    single = (threads.get("flowhmr") == 1 and threads.get("refine") == 1
              and threads.get("correct") == 1)
    ok.append(single)
    print(f"  override 1: flowhmr={threads.get('flowhmr')} refine={threads.get('refine')} -> "
          f"{'OK' if single else 'FAIL'}")
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
