"""Check the GPU facts the page uses: `/api/health` and `cuda_probe` agree.

Both read the same NVML module, so a machine with a card must report the same
total, and a machine without one must report `gpu: null` rather than fail.

usage: check.cmd check_gpu_cpp.py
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
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "cuda_probe.exe"
PORT = 8871


def probe() -> dict[str, str]:
    result = subprocess.run([str(PROBE)], capture_output=True, text=True)
    fields = {}
    for line in (result.stdout or "").strip().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key] = value
    fields["_rc"] = str(result.returncode)
    return fields


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="gpu_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                            timeout=1) as reply:
                    health = json.loads(reply.read())
                    if Path(health["root"]).resolve() != root.resolve():
                        raise SystemExit(f"port {PORT} is held by another server")
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise SystemExit("the server did not come up")

        fields = probe()
        count = int(fields.get("count", "0") or 0)
        gpu = health.get("gpu")
        if count == 0:
            absent = gpu is None and fields.get("_rc") in ("1", "2")
            ok.append(absent)
            print(f"  no card: health gpu={gpu} probe rc={fields.get('_rc')} -> "
                  f"{'OK' if absent else 'FAIL'}")
        else:
            total = int(fields.get("device.0.total", "0"))
            free = int(fields.get("device.0.free", "0"))
            health_total = int(gpu.get("total_mb", 0)) if gpu else 0
            health_free = int(gpu.get("free_mb", 0)) if gpu else 0
            agrees = (gpu is not None and gpu.get("name") == fields.get("device.0.name")
                      and abs(health_total - total // (1024 * 1024)) <= 1
                      and 0 <= health_free <= health_total)
            ok.append(agrees)
            print(f"  card: name={gpu.get('name') if gpu else None} "
                  f"total_mb={health_total} free_mb={health_free} -> "
                  f"{'OK' if agrees else 'FAIL'}")

            # A second read has to answer too: the page refreshes it every poll.
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                        timeout=5) as reply:
                again = json.loads(reply.read())
            fresh = (again.get("gpu") is not None
                     and 0 <= int(again["gpu"]["free_mb"]) <= health_total)
            ok.append(fresh)
            print(f"  second read: free_mb={again['gpu']['free_mb']} -> "
                  f"{'OK' if fresh else 'FAIL'}")

        status = health.get("status")
        ok.append(status == "ok")
        print(f"  health still ok: {status} -> {'OK' if status == 'ok' else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
