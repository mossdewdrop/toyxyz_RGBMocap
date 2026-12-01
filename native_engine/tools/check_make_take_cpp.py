"""Check the take splitter against `mocap.people_store.visible_runs`.

usage: runtime/python.exe native_engine/tools/check_make_take_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from runtime_names import exe

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.people_store import visible_runs  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "make_take.exe"
FRAMES = 40
FPS = 30.0
# Person 1 is visible in two stretches, person 2 in one later stretch.
OBSERVATIONS = {1: list(range(0, 14)) + list(range(30, 40)),
                2: list(range(16, 28))}


def fixture(root: Path) -> Path:
    project = root / "demo"
    project.mkdir(parents=True)
    (project / "input.mp4").write_bytes(b"clip" * 128)
    (project / "project.json").write_text(json.dumps(
        {"frames": FRAMES, "fps": FPS, "width": 1920, "height": 1080,
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    people, frames, boxes = [], [], []
    for slot, indices in OBSERVATIONS.items():
        for frame in indices:
            people.append(slot)
            frames.append(frame)
            boxes.append([float(frame), 10.0, float(frame) + 50.0, 90.0])
    (project / "people").mkdir()
    np.savez(project / "people" / "observations.npz",
             person=np.asarray(people, np.int64), frame=np.asarray(frames, np.int64),
             boxes=np.asarray(boxes, np.float32))
    for slot in OBSERVATIONS:
        folder = project / "people" / f"person_{slot:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        table = np.full((FRAMES, 4), -1.0, np.float32)
        seen = np.zeros(FRAMES, bool)
        for frame in OBSERVATIONS[slot]:
            table[frame] = [float(frame), 10.0, float(frame) + 50.0, 90.0]
            seen[frame] = True
        np.savez(folder / "tracking.npz", boxes=table, observed=seen,
                 K=np.eye(3, dtype=np.float32))
    # The take splitter records each interval on its person, which is where the
    # People strip reads them from.
    (project / "people.json").write_text(json.dumps({
        "version": 1, "active": 1, "observations": "people/observations.npz",
        "people": [{"id": slot, "name": f"Person {slot}", "checked": True,
                    "color": "#56b6a7" if slot == 1 else "#4e79a7",
                    "preview": f"people/person_{slot:04d}", "takes": []}
                   for slot in OBSERVATIONS]}), encoding="utf-8")
    return project


def run(project: Path, *extra: str) -> list[dict]:
    process = subprocess.run([str(EXE), "--project", str(project), *extra],
                             capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"make_take failed: {process.stderr}")
    for line in process.stdout.strip().splitlines():
        print("  " + line)
    takes = []
    for line in process.stdout.strip().splitlines():
        fields = dict(piece.split("=", 1) for piece in line.split() if "=" in piece)
        if "take" not in fields:
            continue
        begin, finish = (int(piece) for piece in fields["take"].split("_"))
        takes.append({"begin": begin, "end": finish, "person": int(fields["person"]),
                      "frames": int(fields["frames"])})
    return takes


def case(name: str, expected_person: int, start: int, end: int) -> bool:
    root = Path(tempfile.mkdtemp(prefix="take_"))
    project = fixture(root)
    takes = [take for take in run(project, "--start", str(start), "--end", str(end))
             if take["person"] == expected_person]
    indices = [frame for frame in OBSERVATIONS[expected_person] if start <= frame < end]
    expected = [list(pair) for pair in visible_runs(indices, FPS, start, end)]
    shapes_ok = ([[take["begin"], take["end"]] for take in takes] == expected
                 and all(take["frames"] == take["end"] - take["begin"] for take in takes))
    details_ok = shapes_ok
    if details_ok:
        manifest = json.loads((project / "people.json").read_text(encoding="utf-8"))
        person = next(entry for entry in manifest["people"]
                      if entry["id"] == expected_person)
        for window in expected:
            folder = project / "people" / f"person_{expected_person:04d}" / "takes"
            take = folder / f"{window[0]:09d}_{window[1]:09d}"
            state = json.loads((take / "project.json").read_text(encoding="utf-8"))
            tracking = np.load(take / "tracking.npz")
            parent = np.load(project / "people" / f"person_{expected_person:04d}" /
                             "tracking.npz")
            # The People strip lists the take, and the record is the interval.
            relative = take.relative_to(project).as_posix()
            recorded = [entry for entry in person.get("takes", [])
                        if entry["project"] == relative]
            details_ok = details_ok and (
                state["person_frames"] == window
                and state["frames"] == FRAMES
                and state["people_root"] == "../../../.."
                and state["person_id"] == expected_person
                and state["pipeline"]["model"] == "flowhmr"
                and len(recorded) == 1
                and recorded[0]["first"] == window[0]
                and recorded[0]["end"] == window[1]
                and np.array_equal(tracking["boxes"], parent["boxes"][window[0]:window[1]])
                and np.array_equal(tracking["observed"],
                                   parent["observed"][window[0]:window[1]])
                and np.array_equal(tracking["K"], parent["K"])
                and (take / "input.mp4").read_bytes() == (project / "input.mp4").read_bytes())
    ok = shapes_ok and details_ok
    print(f"  {name}: takes={takes} expected={expected} details={details_ok} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def server_case() -> bool:
    """`POST /api/projects/<id>/take` splits the same way through the server."""
    import shutil
    import time
    import urllib.request

    root = Path(tempfile.mkdtemp(prefix="take_api_"))
    shutil.copytree(ROOT / "web", root / "web")
    tools = root / "native_engine" / "gpu_run"
    tools.mkdir(parents=True)
    shutil.copy2(EXE, tools / exe("make_take"))
    staging = Path(tempfile.mkdtemp(prefix="take_stage_"))
    fixture(staging)
    (root / "projects").mkdir()
    shutil.move(str(staging / "demo"), str(root / "projects" / "demo"))
    server = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
    process = subprocess.Popen([str(server), "--port", "8853", "--root", str(root)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8853/api/health",
                                            timeout=1) as reply:
                    if Path(json.loads(reply.read())["root"]).resolve() != root.resolve():
                        raise SystemExit("port 8853 is held by another server")
                break
            except OSError:
                time.sleep(0.25)
        request = urllib.request.Request(
            "http://127.0.0.1:8853/api/projects/demo/take",
            data=json.dumps({"start": 8, "end": 36}).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            body = json.loads(reply.read())
            status = reply.status
        # The take serves its own window: the boxes are already trimmed, so the
        # overlay indexes them with the frames the timeline shows.
        take_url = ("http://127.0.0.1:8853/api/projects/demo/people/person_0001/"
                    "takes/000000008_000000014/tracking.json")
        with urllib.request.urlopen(take_url, timeout=30) as reply:
            window = json.loads(reply.read())
        parent = np.load(root / "projects/demo/people/person_0001/tracking.npz")
        trimmed = (window.get("frames") == 6 and window.get("first") == 0
                   and window.get("person") == 1
                   and np.allclose(np.asarray(window.get("boxes"), np.float32),
                                   parent["boxes"][8:14]))
    finally:
        process.terminate()
        process.wait(timeout=5)
    listed = {(take["person_frames"][0], take["person_frames"][1]): take["frames"]
              for take in body.get("takes", [])}
    expected = {(8, 14): 6, (30, 36): 6, (16, 28): 12}
    ok = status == 200 and listed == expected
    print(f"  server take: status={status} takes={listed} -> {'OK' if ok else 'FAIL'}")
    print(f"  take tracking: frames={window.get('frames')} first={window.get('first')} "
          f"trimmed={trimmed} -> {'OK' if trimmed else 'FAIL'}")
    return ok and trimmed


def main() -> int:
    ok = []
    ok.append(case("full clip, first person", 1, 0, FRAMES))
    root = Path(tempfile.mkdtemp(prefix="take_person_"))
    project = fixture(root)
    takes = [[take["begin"], take["end"]] for take in run(project, "--person", "2")]
    expected = [list(pair) for pair in visible_runs(OBSERVATIONS[2], FPS, 0, FRAMES)]
    ok.append(takes == expected and len(takes) == 1)
    print(f"  person filter: takes={takes} expected={expected} "
          f"-> {'OK' if takes == expected else 'FAIL'}")
    ok.append(case("trimmed range", 1, 8, 36))
    root = Path(tempfile.mkdtemp(prefix="take_none_"))
    project = fixture(root)
    empty = subprocess.run([str(EXE), "--project", str(project), "--start", "14", "--end", "15"],
                           capture_output=True, text=True)
    rejected = empty.returncode != 0 and "no visible interval" in empty.stderr
    ok.append(rejected)
    print(f"  empty range: rc={empty.returncode} -> {'OK' if rejected else 'FAIL'}")
    ok.append(server_case())
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
