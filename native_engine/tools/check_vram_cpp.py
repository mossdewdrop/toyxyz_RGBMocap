"""Check the card-aware residency plan and the per-stage VRAM report.

The FlowHMR stage used to start SAM before the camera solve so its graph loading
overlapped, which needs room for both services at once and failed on an 8 GiB card.
The stage now asks `vram::flowhmr_plan` what the card can hold and either overlaps
them or loads them one after the other, and refuses with numbers when even one
service does not fit. The server reports what each stage really put on the card.

usage: check.cmd check_vram_cpp.py
"""
from __future__ import annotations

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
from pathlib import Path

from runtime_names import link_tree

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "flowhmr_project.exe"
SAM = ROOT / "native_engine" / "build_gpu" / "Release" / "sam_service.exe"
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "cuda_probe.exe"
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"
GIB = 1024 ** 3


def plan(project: Path, budget: int | None) -> tuple[int, str, float]:
    arguments = [str(EXE), "--project", str(project), "--plan-only"]
    environment = dict(os.environ)
    environment.pop("RGB_MOCAP_GPU_MEM_LIMIT", None)
    if budget is None:
        environment.pop("MOCAP_VRAM_BUDGET", None)
    else:
        environment["MOCAP_VRAM_BUDGET"] = str(budget)
    started = time.monotonic()
    result = subprocess.run(arguments, capture_output=True, text=True, env=environment)
    return result.returncode, (result.stdout or "") + (result.stderr or ""), time.monotonic() - started


def card_gib() -> float:
    if not PROBE.is_file():
        return 0.0
    result = subprocess.run([str(PROBE)], capture_output=True, text=True)
    for line in (result.stdout or "").splitlines():
        if line.startswith("device.0.total="):
            return int(line.split("=", 1)[1]) / GIB
    return 0.0


def call(port: int, method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def wait_for(port: int, job_id: str, states: tuple, limit: float) -> tuple:
    started = time.monotonic()
    detail = {}
    while time.monotonic() - started < limit:
        _, detail = call(port, "GET", f"/api/jobs/{job_id}")
        if detail.get("state") in states:
            return detail.get("state"), detail
        time.sleep(0.5)
    return "timeout", detail


def main() -> int:
    if not EXE.is_file():
        print("  skipped: flowhmr_project is not built")
        return 0
    if not (PROJECT / "tracking.npz").is_file():
        print("  skipped: the recorded project has no tracking")
        return 0
    work = Path(tempfile.mkdtemp(prefix="vram_plan_"))
    folder = work / "project"
    shutil.copytree(PROJECT, folder)
    person = folder / "people" / "person_0001"
    person.mkdir(parents=True, exist_ok=True)
    if not (person / "tracking.npz").is_file():
        shutil.copyfile(folder / "tracking.npz", person / "tracking.npz")
    ok = []

    # Room for both services: the overlap that keeps a large card fast survives.
    code, text, _ = plan(folder, 12 * GIB)
    overlap = code == 0 and "loading SAM while the camera solves" in text
    ok.append(overlap)
    print(f"  12 GiB budget: {'overlap' if overlap else text.strip().splitlines()[0]} -> "
          f"{'OK' if overlap else 'FAIL'}")

    # Room for one: the two load one after the other instead of failing mid-run.
    code, text, _ = plan(folder, 7 * GIB)
    sequential = code == 0 and "one after the other" in text
    ok.append(sequential)
    print(f"  7 GiB budget: {'sequential' if sequential else text.strip().splitlines()[0]} -> "
          f"{'OK' if sequential else 'FAIL'}")

    # No room even for one: refused before a model is loaded, and it says why.
    code, text, elapsed = plan(folder, 2 * GIB)
    refused = (code != 0 and "needs at least" in text and "not starting any model" in text
               and elapsed < 20.0)
    ok.append(refused)
    print(f"  2 GiB budget: exit={code} after {elapsed:.1f}s -> {'OK' if refused else 'FAIL'}")

    # Without an override the verdict follows the card this check runs on.
    total = card_gib()
    code, text, _ = plan(folder, None)
    if total <= 0.0:
        print("  no GPU: the default plan is skipped")
    else:
        # The store here has the per-iteration SAM graphs (5.3 GiB) and VGGT (5.7 GiB).
        expected = "loading SAM while the camera solves" if total >= 11.0 else "one after the other"
        matched = code == 0 and expected in text
        ok.append(matched)
        print(f"  {total:.1f} GiB card: {expected} -> {'OK' if matched else 'FAIL'}")

    # A layout that is not on disk is an error, not a silent fallback. The point is
    # that it fails before loading anything, so the store is read, not loaded.
    graphs = ROOT / "models" / "graphs" / "sam"
    constants = ROOT / "data" / "sam" / "constants.bin"
    if (graphs / "body_loop.onnx").is_file():
        # A deployment that exported the fused graphs has nothing here to refuse, and its
        # exit 0 is the right answer; say so rather than reading it as a regression.
        print("  the store already carries the fused graphs: the refusal cannot be tested here")
    elif SAM.is_file() and graphs.is_dir() and constants.is_file():
        result = subprocess.run([str(SAM), "--models", str(graphs),
                                 "--constants", str(constants), "--layout", "fused"],
                                capture_output=True, text=True, timeout=120)
        message = (result.stdout or "") + (result.stderr or "")
        rejected = result.returncode != 0 and "body_loop" in message
        ok.append(rejected)
        print(f"  fused layout without the graphs: exit={result.returncode} -> "
              f"{'OK' if rejected else 'FAIL'}")

    # What ran, and how much of the card it took, is on the job.
    if not SERVER.is_file() or not (PROJECT / "input.mp4").is_file():
        print("  skipped: the server or the recorded clip is missing")
    else:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        root = Path(tempfile.mkdtemp(prefix="vram_job_"))
        shutil.copytree(PROJECT, root / "projects" / "clip")
        shutil.copytree(ROOT / "web", root / "web")
        for name in ("models", "data"):
            link_tree(str(ROOT / name), str(root / name))
        environment = dict(os.environ)
        environment.pop("MOCAP_VRAM_BUDGET", None)
        server = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  env=environment)
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
                    break
                except OSError:
                    time.sleep(0.25)
            _, job = call(port, "POST", "/api/jobs", {"project": "clip", "from": "detect"})
            state, detail = wait_for(port, job["id"], ("finished", "failed", "cancelled"), 300)
            stages = (detail.get("vram") or {}).get("stages") or {}
            peak = int((stages.get("people") or {}).get("peak_mb") or 0)
            _, with_log = call(port, "GET", f"/api/jobs/{job['id']}")
            logged = "vram: people peak" in (with_log.get("log") or "")
            reported = state == "finished" and peak > 0 and logged
            ok.append(reported)
            print(f"  people peak: state={state} peak={peak} MiB logged={logged} -> "
                  f"{'OK' if reported else 'FAIL'}")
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
