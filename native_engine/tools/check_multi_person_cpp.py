"""Check that every checked person gets their own motion, not just the active one.

The reference reconstructs all ticked people in one run and keeps each person's
results beside their tracking. This drives the real server over a two-person clip
and asserts the layout: the active person at the project root (what the timeline
and the viewport read) and everyone else in `people/person_000N/motion/`.

usage: check.cmd check_multi_person_cpp.py
"""
from __future__ import annotations

import json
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
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
FIXTURE = ROOT / "projects" / "_native_sam_test" / "person_001"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def main() -> int:
    if not SERVER.is_file() or not (FIXTURE / "input.mp4").is_file():
        print("  skipped: the server or the recorded clip is missing")
        return 0
    port = free_port()
    root = Path(tempfile.mkdtemp(prefix="multi_person_"))
    project = root / "projects" / "clip"
    shutil.copytree(FIXTURE, project)
    shutil.copytree(ROOT / "web", root / "web")
    for name in ("models", "data"):
        link_tree(str(ROOT / name), str(root / name))

    def call(method: str, path: str, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                         method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return reply.status, json.loads(reply.read() or b"{}")
        except urllib.error.HTTPError as failure:
            return failure.code, json.loads(failure.read() or b"{}")

    def run(project_id: str, start: str, limit: float) -> str:
        status, job = call("POST", "/api/jobs", {"project": project_id, "from": start})
        if status != 202:
            return f"rejected {status}"
        started = time.monotonic()
        while time.monotonic() - started < limit:
            _, detail = call("GET", f"/api/jobs/{job['id']}")
            if detail.get("state") in ("finished", "failed", "cancelled"):
                return detail["state"]
            time.sleep(2)
        return "timeout"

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
        found = run("clip", "detect", 900)
        manifest = json.loads((project / "people.json").read_text(encoding="utf-8"))
        slots = [person["id"] for person in manifest.get("people", [])]
        detected = found == "finished" and len(slots) >= 2
        ok.append(detected)
        print(f"  two people found: {found} {slots} -> {'OK' if detected else 'FAIL'}")
        if not detected:
            return 1

        for slot in slots:
            call("POST", "/api/projects/clip/person", {"person": slot, "checked": True})
        manifest = json.loads((project / "people.json").read_text(encoding="utf-8"))
        checked = [person["id"] for person in manifest.get("people", [])
                   if person.get("checked")]
        active = int(manifest.get("active") or checked[0])
        both = len(checked) == len(slots)
        ok.append(both)
        print(f"  everyone checked: {checked} active={active} -> {'OK' if both else 'FAIL'}")

        state = run("clip", "people", 3600)
        finished = state == "finished"
        ok.append(finished)
        print(f"  chain: {state} -> {'OK' if finished else 'FAIL'}")
        if not finished:
            # The chain's own log says why, and it is usually the card: this check runs the
            # whole pipeline and refuses to fit on a GPU someone else is using.
            log = project / ".job.log"
            if log.is_file():
                errors = [line for line in log.read_text(encoding="utf-8",
                                                         errors="replace").splitlines()
                          if line.startswith("error:")]
                print(f"    {errors[-1][:160] if errors else 'no error line in the job log'}")

        root_motion = (project / "motion.bvh").is_file()
        ok.append(root_motion)
        print(f"  active person at the project root: motion.bvh={root_motion} -> "
              f"{'OK' if root_motion else 'FAIL'}")
        for slot in slots:
            if slot == active:
                continue
            folder = project / "people" / f"person_{slot:04d}" / "motion"
            wanted = ("motion.bvh", "motion_mesh.json", "flow_prediction.npz")
            absent = [name for name in wanted if not (folder / name).is_file()]
            own = not absent
            ok.append(own)
            print(f"  person {slot}: {len(wanted) - len(absent)}/{len(wanted)} in "
                  f"people/person_{slot:04d}/motion -> {'OK' if own else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
