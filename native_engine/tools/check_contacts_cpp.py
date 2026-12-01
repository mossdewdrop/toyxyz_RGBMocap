"""Check the contact-timing API against `mocap/foot_contacts.py`.

The server exposes the automatic contact runs from the correction report and the
saved manual edit. This drives both verbs and cross-reads the records with the
Python reference, so a project written by either side stays usable in the other.
It also checks that a correction-only job skips the people and motion stages.

The stage executables are replaced by `project_probe`, which waits when called
with `--project`, so no GPU is needed.

usage: check.cmd check_contacts_cpp.py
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

from runtime_names import exe

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "project_probe.exe"
PORT = 8864
FRAMES = 12
FPS = 30.0
AUTOMATIC = [[[0, 4], [8, 12]], [[2, 6]]]

sys.path.insert(0, str(ROOT / "_legacy_python"))
from mocap import foot_contacts as reference  # noqa: E402


def call(method: str, path: str, payload=None, timeout: float = 10.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def fixture(root: Path) -> Path:
    shutil.copytree(ROOT / "web", root / "web")
    tools = root / "native_engine" / "gpu_run"
    tools.mkdir(parents=True)
    for name in ("correct_flow", "export_flow", "export_mesh", "flowhmr_project"):
        shutil.copy2(PROBE, tools / exe(name))
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "input.mp4").write_bytes(b"clip" * 64)
    (project / "project.json").write_text(json.dumps(
        {"frames": FRAMES, "fps": FPS, "width": 640, "height": 360,
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    (project / "flow_prediction.npz").write_bytes(b"prediction" * 32)
    (project / "corrected_initial_correction.json").write_text(json.dumps(
        {"version": 1, "stage": "corrected_initial", "frames": FRAMES,
         "automatic_ranges": AUTOMATIC}), encoding="utf-8")
    # A project whose motion chain never ran: a correction-only job must refuse it.
    bare = root / "projects" / "bare"
    bare.mkdir(parents=True)
    (bare / "project.json").write_text(json.dumps(
        {"frames": FRAMES, "fps": FPS, "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    return project


def context_for(project: Path) -> dict:
    stat = (project / "flow_prediction.npz").stat()
    return {"frames": FRAMES, "fps": FPS,
            "sources": {"flow_prediction.npz": [stat.st_size, stat.st_mtime_ns]}}


def pairs(runs):
    return [[int(start), int(end)] for start, end in runs or []]


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="contacts_root_"))
    project = fixture(root)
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

        status, document = call("GET", "/api/projects/demo/contacts")
        automatic = document.get("automatic") or {}
        first = (status == 200 and pairs(automatic.get("left")) == AUTOMATIC[0]
                 and pairs(automatic.get("right")) == AUTOMATIC[1]
                 and document.get("manual") is None)
        ok.append(first)
        print(f"  automatic runs: status={status} left={pairs(automatic.get('left'))} "
              f"manual={document.get('manual')} -> {'OK' if first else 'FAIL'}")

        status, _ = call("POST", "/api/projects/demo/contacts",
                         {"feet": {"left": [[0, 99]]}})
        ok.append(status == 400)
        print(f"  out of range: {status} -> {'OK' if status == 400 else 'FAIL'}")

        # Overlaps and order are merged the way the reference record layer does.
        status, document = call("POST", "/api/projects/demo/contacts",
                                {"feet": {"left": [[4, 8], [0, 6]], "right": [[2, 6]]}})
        manual = document.get("manual") or {}
        merged = status == 200 and pairs(manual.get("left")) == [[0, 8]]
        ok.append(merged)
        print(f"  merged save: {status} left={pairs(manual.get('left'))} -> "
              f"{'OK' if merged else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/contacts",
                                {"feet": {"left": [[0, 4], [8, 12]], "right": [[2, 6]]}})
        manual = document.get("manual") or {}
        saved = (status == 200 and pairs(manual.get("left")) == [[0, 4], [8, 12]]
                 and pairs(manual.get("right")) == [[2, 6]])
        ok.append(saved)
        print(f"  save: {status} manual={manual} -> {'OK' if saved else 'FAIL'}")

        state_file = project / "footlock_initial_state.json"
        state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
        slots = [name for name in ("footlock_initial_edit0.json",
                                   "footlock_initial_edit1.json") if (project / name).exists()]
        # Each save writes the slot the state does not point at, so the previous
        # payload is still whole; the state must name one that exists.
        has_state = (state.get("manual") is True
                     and state.get("file") in ("footlock_initial_edit0.json",
                                               "footlock_initial_edit1.json")
                     and (project / str(state.get("file"))).exists())
        ok.append(has_state)
        print(f"  records: state={state.get('manual')} file={state.get('file')} "
              f"slots={slots} -> {'OK' if has_state else 'FAIL'}")

        # The Python reference must read what the server wrote, and vice versa.
        ranges, revision, warning = reference.read_edit(
            str(project), "initial", context_for(project))
        shared = (ranges is not None and pairs(ranges[0]) == [[0, 4], [8, 12]]
                  and pairs(ranges[1]) == [[2, 6]] and not warning)
        ok.append(shared)
        print(f"  python reads cpp: ranges={pairs(ranges[0]) if ranges else None} "
              f"warning={warning!r} -> {'OK' if shared else 'FAIL'}")

        reference.save_edit(str(project), "initial",
                            [[(1, 3), (9, 11)], [(0, 2)]], context_for(project))
        status, document = call("GET", "/api/projects/demo/contacts")
        manual = document.get("manual") or {}
        mirrored = (status == 200 and pairs(manual.get("left")) == [[1, 3], [9, 11]]
                    and pairs(manual.get("right")) == [[0, 2]])
        ok.append(mirrored)
        print(f"  cpp reads python: {manual} -> {'OK' if mirrored else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/contacts", {"manual": False})
        cleared = (status == 200 and document.get("manual") is None
                   and reference.read_edit(str(project), "initial",
                                           context_for(project))[0] is None)
        ok.append(cleared)
        print(f"  clear: status={status} manual={document.get('manual')} -> "
              f"{'OK' if cleared else 'FAIL'}")

        # Hand intervals travel in the same record, as tracks three and four.
        status, document = call("POST", "/api/projects/demo/contacts",
                                {"feet": {"left": [[0, 4]], "right": []},
                                 "hands": {"left": [[6, 9]], "right": []}})
        manual = document.get("manual") or {}
        hands = manual.get("hands") or {}
        hand_ok = (status == 200 and pairs(manual.get("left")) == [[0, 4]]
                   and pairs(hands.get("left")) == [[6, 9]]
                   and pairs(hands.get("right")) == [])
        saved_ranges = reference.read_edit(str(project), "initial", context_for(project))[0]
        ok.append(hand_ok and saved_ranges is not None and len(saved_ranges) == 4
                  and pairs(saved_ranges[2]) == [[6, 9]])
        print(f"  hand timing: status={status} hands={hands} -> "
              f"{'OK' if hand_ok else 'FAIL'}")

        status, _ = call("POST", "/api/jobs", {"project": "bare", "from": "correct"})
        ok.append(status == 409)
        print(f"  correction without motion: {status} -> "
              f"{'OK' if status == 409 else 'FAIL'}")

        status, _ = call("POST", "/api/jobs", {"project": "bare", "from": "flowhmr"})
        ok.append(status == 409)
        print(f"  motion without people: {status} -> {'OK' if status == 409 else 'FAIL'}")

        status, _ = call("POST", "/api/jobs", {"project": "demo", "from": "bogus"})
        ok.append(status == 400)
        print(f"  unknown start: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, job = call("POST", "/api/jobs", {"project": "demo", "from": "correct"})
        started = status == 202
        stages = {}
        if started:
            for _ in range(40):
                time.sleep(0.25)
                stages = json.loads((project / "project.json").read_text(
                    encoding="utf-8")).get("stages", {})
                # The stand-in prediction is not a real motion, so the chain reaches
                # its first late stage and stops there.
                if "correct" in stages or "place" in stages:
                    break
            call("POST", f"/api/jobs/{job['id']}/cancel")
            for _ in range(40):
                time.sleep(0.25)
                _, detail = call("GET", f"/api/jobs/{job['id']}")
                if detail.get("state") != "running":
                    break
        skipped = "people" not in stages and "flowhmr" not in stages
        reached = "correct" in stages or "place" in stages
        ok.append(started and skipped and reached)
        print(f"  correction-only job: status={status} stages={sorted(stages)} -> "
              f"{'OK' if started and skipped and reached else 'FAIL'}")

        # Switching the followed person re-runs the motion stage only.
        (project / "people.json").write_text(json.dumps(
            {"people": [{"id": 1, "name": "Person 1"}, {"id": 2, "name": "Person 2"}],
             "active": 2}), encoding="utf-8")
        status, job = call("POST", "/api/jobs", {"project": "demo", "from": "flowhmr"})
        stages = {}
        if status == 202:
            for _ in range(40):
                time.sleep(0.25)
                stages = json.loads((project / "project.json").read_text(
                    encoding="utf-8")).get("stages", {})
                if "flowhmr" in stages:
                    break
            call("POST", f"/api/jobs/{job['id']}/cancel")
            for _ in range(40):
                time.sleep(0.25)
                _, detail = call("GET", f"/api/jobs/{job['id']}")
                if detail.get("state") != "running":
                    break
        motion_only = status == 202 and "people" not in stages and "flowhmr" in stages
        ok.append(motion_only)
        print(f"  motion-only job: status={status} stages={sorted(stages)} -> "
              f"{'OK' if motion_only else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
