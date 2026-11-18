"""Check that a project written before the people folder layout still opens.

Older projects keep one `person_NNN` directory at the project root and no
`people.json`. Nothing is moved on open: the port lists what is there, serves the
person's tracking, motion and thumbnail from that folder, and flags the project as
legacy so the window can say the next reconstruction writes the current layout.

usage: check.cmd check_legacy_cpp.py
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
PORT = 8886
PNG = b"\x89PNG\r\n\x1a\n" + b"legacy"
FRAMES = 8


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            body = reply.read()
            try:
                return reply.status, json.loads(body or b"{}"), reply.headers
            except (json.JSONDecodeError, UnicodeDecodeError):
                return reply.status, body, reply.headers
    except urllib.error.HTTPError as failure:
        body = failure.read()
        try:
            return failure.code, json.loads(body or b"{}"), failure.headers
        except (json.JSONDecodeError, UnicodeDecodeError):
            return failure.code, body, failure.headers


def fixture(root: Path) -> None:
    project = root / "projects" / "old"
    person = project / "person_001"
    person.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps(
        {"frames": FRAMES, "fps": 30.0, "width": 640, "height": 360,
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    boxes = np.tile(np.array([[10.0, 20.0, 110.0, 220.0]], np.float32), (FRAMES, 1))
    np.savez(person / "tracking.npz", boxes=boxes, observed=np.ones(FRAMES, bool),
             K=np.eye(3, dtype=np.float32))
    (person / "motion.bvh").write_bytes(b"HIERARCHY\nROOT Hips\n")
    (person / "thumbnail.png").write_bytes(PNG)
    # A current project, so the legacy branch is not what always answers.
    modern = root / "projects" / "new"
    (modern / "people" / "person_0001").mkdir(parents=True)
    (modern / "project.json").write_text(json.dumps(
        {"frames": FRAMES, "fps": 30.0}), encoding="utf-8")
    (modern / "people.json").write_text(json.dumps({
        "version": 1, "active": 1,
        "people": [{"id": 1, "name": "Modern", "checked": True, "color": "#56b6a7",
                    "preview": "people/person_0001"}]}), encoding="utf-8")
    # The reference keeps a person's reconstructed interval as a take; reading it
    # is what lets a Python-written project show more than the active person.
    takes = root / "projects" / "taker"
    take = takes / "people" / "person_0002" / "takes" / "000000000_000000004"
    take.mkdir(parents=True)
    (takes / "project.json").write_text(json.dumps(
        {"frames": FRAMES, "fps": 30.0}), encoding="utf-8")
    (takes / "people.json").write_text(json.dumps({
        "version": 1, "active": 1,
        "people": [{"id": 2, "name": "Person 2", "checked": True, "color": "#4e79a7",
                    "preview": "people/person_0002"}]}), encoding="utf-8")
    (take / "motion.bvh").write_bytes(b"HIERARCHY\nTAKE\n")
    shutil.copytree(ROOT / "web", root / "web")


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is missing")
        return 0
    root = Path(tempfile.mkdtemp(prefix="legacy_root_"))
    fixture(root)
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

        status, detail, _ = call("GET", "/api/projects/old")
        people = detail.get("people") or []
        listed = (status == 200 and detail.get("legacy") is True and len(people) == 1
                  and people[0].get("id") == 1 and detail.get("active") == 1)
        ok.append(listed)
        print(f"  legacy listed: status={status} legacy={detail.get('legacy')} "
              f"people={[person.get('id') for person in people]} -> "
              f"{'OK' if listed else 'FAIL'}")

        status, tracking, _ = call("GET", "/api/projects/old/tracking.json")
        tracked = (status == 200 and tracking.get("frames") == FRAMES
                   and tracking.get("person") == 1
                   and tracking.get("boxes", [None])[0] is not None)
        ok.append(tracked)
        print(f"  legacy tracking: status={status} frames={tracking.get('frames')} -> "
              f"{'OK' if tracked else 'FAIL'}")

        status, body, headers = call("GET", "/api/projects/old/people/1/motion.bvh")
        served = (status == 200 and b"HIERARCHY" in body
                  and 'filename="Person 1.bvh"' in headers.get("Content-Disposition", ""))
        ok.append(served)
        print(f"  legacy motion: status={status} "
              f"name={headers.get('Content-Disposition')} -> {'OK' if served else 'FAIL'}")

        status, body, _ = call("GET", "/api/projects/old/people/1/thumbnail.png")
        thumb = status == 200 and body[:8] == PNG[:8]
        ok.append(thumb)
        print(f"  legacy thumbnail: status={status} -> {'OK' if thumb else 'FAIL'}")

        # A person's motion inside a take folder is served through the same route.
        status, detail, _ = call("GET", "/api/projects/taker")
        people = detail.get("people") or []
        owned = bool(people) and people[0].get("has_motion") is True
        status_file, body, headers = call("GET", "/api/projects/taker/people/2/motion.bvh")
        served_take = (status_file == 200 and b"TAKE" in body
                       and 'filename="Person 2.bvh"'
                       in headers.get("Content-Disposition", ""))
        ok.append(owned and served_take)
        print(f"  take as motion: has_motion={owned} status={status_file} -> "
              f"{'OK' if owned and served_take else 'FAIL'}")

        status, modern, _ = call("GET", "/api/projects/new")
        current = (status == 200 and modern.get("legacy") is None
                   and [person.get("name") for person in modern.get("people", [])]
                   == ["Modern"])
        ok.append(current)
        print(f"  current project: legacy={modern.get('legacy')} -> "
              f"{'OK' if current else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
