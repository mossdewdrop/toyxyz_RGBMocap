"""Check the job chain's correction stage: arguments, then a real BVH end to end.

The GPU stages need the ONNX services, so this check covers the wiring around
them: the arguments the server hands to `correct_flow`, and that those arguments
plus `export_flow` produce a motion from a project directory.

usage: runtime/python.exe native_engine/tools/check_pipeline_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_correct_flow_cpp import contacts, synthetic_prediction  # noqa: E402

SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
TOOLS = ROOT / "native_engine" / "build_gpu" / "Release"
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"


def arguments(project: Path) -> list[str]:
    process = subprocess.run([str(SERVER), "--correction-args", str(project), "--root", str(ROOT)],
                             capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"correction arguments failed: {process.stdout}{process.stderr}")
    return process.stdout.strip().split(" ")


def expected(project: Path, preset: str, mode: str, floor, hand: bool) -> list[str]:
    values = ["--model", MODEL.as_posix(),
              "--prediction", (project / "flow_prediction.npz").as_posix(),
              "--out", (project / "corrected_initial.npz").as_posix(),
              "--preset", preset, "--mode", mode,
              "--report", (project / "corrected_initial_correction.json").as_posix(),
              "--project", project.as_posix()]
    if floor is not None:
        values += ["--floor", f"{floor:.6f}"]
    if hand:
        values += ["--hand-lock", "1"]
    return values


def case(name: str, *, correction: dict, floor_record: dict | None, mode: str = "flat",
         floor=None, hand: bool = False) -> tuple[bool, Path]:
    project = Path(tempfile.mkdtemp(prefix="pipeline_"))
    (project / "project.json").write_text(json.dumps({"fps": 30.0, "correction": correction}),
                                          encoding="utf-8")
    if floor_record is not None:
        (project / "scene_floor.json").write_text(json.dumps(floor_record), encoding="utf-8")
    rng = np.random.default_rng(11)
    np.savez(project / "flow_prediction.npz", **synthetic_prediction(rng, 12))
    actual = arguments(project)
    want = expected(project, correction.get("preset", "normal"), mode, floor, hand)
    ok = [str(piece) for piece in actual] == [str(piece) for piece in want]
    print(f"  {name}: {'OK' if ok else 'FAIL'}")
    if not ok:
        print(f"    cpp  {actual}")
        print(f"    want {want}")
    return ok, project


def serve(root: Path, port: int):
    process = subprocess.Popen([str(SERVER), "--port", str(port), "--root", str(root)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(240):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health",
                                        timeout=1) as reply:
                # A server left on this port by an earlier run answers health too, and every
                # later call would be made against its root instead of this one.
                served = json.loads(reply.read() or b"{}").get("root")
                if served is None or Path(served).resolve() != root.resolve():
                    process.terminate()
                    raise SystemExit(f"port {port} is held by another server")
                return process
        except SystemExit:
            raise
        except Exception:
            time.sleep(0.1)
    process.terminate()
    raise SystemExit("server did not start")


def freshness(project: Path) -> bool:
    """The projects API reports whether the delivered BVH still matches its receipt."""
    import shutil

    root = Path(tempfile.mkdtemp(prefix="pipeline_root_"))
    (root / "web").mkdir(parents=True)
    (root / "web" / "index.html").write_text("<!doctype html>", encoding="utf-8")
    taken = root / "projects" / project.name
    taken.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(project, taken)
    bvh = taken / "motion.bvh"
    stamp = bvh.stat()
    receipt = {"version": 1, "source_stat": [1, 1],
               "outputs": {"motion.bvh": [stamp.st_size, stamp.st_mtime_ns]}}
    (taken / "motion_artifacts.json").write_text(json.dumps(receipt), encoding="utf-8")
    process = serve(root, 8807)
    try:
        first = _projects(8807, project.name)
        # Touching the BVH must retire the receipt.
        bvh.write_bytes(bvh.read_bytes() + b" ")
        second = _projects(8807, project.name)
    finally:
        process.terminate()
        process.communicate(timeout=5)
    ok = first is True and second is False
    print(f"  freshness: current={first} after touch={second} -> {'OK' if ok else 'FAIL'}")
    return ok


def person_choice(project: Path) -> bool:
    """The chain follows `people.json.active`, and the API can switch it."""
    import shutil

    root = Path(tempfile.mkdtemp(prefix="person_root_"))
    (root / "web").mkdir(parents=True)
    (root / "web" / "index.html").write_text("<!doctype html>", encoding="utf-8")
    taken = root / "projects" / project.name
    taken.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(project, taken)
    clip = taken / "input.mp4"
    clip.write_bytes(b"clip" * 64)
    stat = clip.stat()
    people = {"version": 1, "input": [stat.st_size, stat.st_mtime_ns], "active": 1,
              "people": [{"id": 1, "name": "Person 1", "preview": "people/person_0001",
                          "takes": []},
                         {"id": 2, "name": "Person 2", "preview": "people/person_0002",
                          "takes": []}]}
    (taken / "people.json").write_text(json.dumps(people), encoding="utf-8")
    process = serve(root, 8808)
    try:
        before = _flowhmr_person(project.name, root)
        switched = _choose(8808, project.name, 2)
        after = _flowhmr_person(project.name, root)
        rejected = _choose(8808, project.name, 9)
        listed = _projects(8808, project.name, "active")
    finally:
        process.terminate()
        process.communicate(timeout=5)
    ok = before == 1 and after == 2 and switched == 2 and rejected == 400 and listed == 2
    print(f"  person: before={before} switched={switched} after={after} "
          f"rejected={rejected} listed={listed} -> {'OK' if ok else 'FAIL'}")
    return ok


def _flowhmr_person(name: str, root: Path) -> int:
    output = subprocess.run([str(SERVER), "--flowhmr-args", str(root / "projects" / name),
                             "--root", str(root)], capture_output=True, text=True).stdout
    parts = output.split()
    return int(parts[parts.index("--person") + 1]) if "--person" in parts else 0


def _choose(port: int, name: str, person: int) -> int:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/projects/{name}/person",
        data=json.dumps({"person": person}).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:
            return json.loads(reply.read()).get("active")
    except urllib.error.HTTPError as failure:
        return failure.code


def _projects(port: int, name: str, key: str = "bvh_current"):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/projects", timeout=5) as reply:
        body = json.loads(reply.read())
    projects = body if isinstance(body, list) else body.get("projects", [])
    for entry in projects:
        if entry.get("id") == name:
            return entry.get(key)
    return None


def main() -> int:
    ok = []
    passed, project = case("defaults", correction={}, floor_record={"version": 1,
                                                                    "auto_floor": True,
                                                                    "floor": 0.0})
    ok.append(passed)
    passed, _ = case("strong preset with hands", correction={"preset": "strong",
                                                             "hand_lock": True},
                     floor_record={"version": 1, "auto_floor": True, "floor": 0.0},
                     hand=True)
    ok.append(passed)
    passed, _ = case("manual shared floor", correction={},
                     floor_record={"version": 1, "auto_floor": False, "floor": -0.75},
                     floor=-0.75)
    ok.append(passed)
    passed, _ = case("multi level scene", correction={},
                     floor_record={"version": 1, "auto_floor": True, "floor": 0.0,
                                   "mode": "multi_level"}, mode="multi_level")
    ok.append(passed)
    passed, _ = case("migrated floor", correction={"auto_floor": False, "floor": -0.5},
                     floor_record=None, floor=-0.5)
    ok.append(passed)

    # The arguments have to drive a real motion out the other side.
    pending = project / "corrected_initial_correct_pending.json"
    pending.write_text(json.dumps({"stage": "correct"}), encoding="utf-8")
    values = arguments(project)
    corrected = subprocess.run([str(TOOLS / "correct_flow.exe"), *values],
                               capture_output=True, text=True)
    if corrected.returncode != 0:
        raise SystemExit(f"correct_flow failed: {corrected.stderr}")
    exported = subprocess.run([str(TOOLS / "export_flow.exe"), "--model", str(MODEL),
                               "--prediction", str(project / "corrected_initial.npz"),
                               "--out", str(project / "motion.bvh")], capture_output=True,
                              text=True)
    if exported.returncode != 0:
        raise SystemExit(f"export_flow failed: {exported.stderr}")
    lines = len((project / "motion.bvh").read_text(encoding="utf-8").splitlines())
    record = json.loads((project / "corrected_initial_correction.json").read_text(encoding="utf-8"))
    corrected = (project / "corrected_initial.npz").stat()
    source = (project / "flow_prediction.npz").stat()
    chain_ok = (lines > 12 and record["stage"] == "corrected_initial" and record["frames"] == 12
                and record["output"] == [corrected.st_size, corrected.st_mtime_ns]
                and record["source"] == [source.st_size, source.st_mtime_ns]
                and not pending.exists())
    print(f"  chain: bvh lines={lines} report={record['stage']} frames={record['frames']} "
          f"receipts={chain_ok} pending cleared={not pending.exists()} "
          f"-> {'OK' if chain_ok else 'FAIL'}")
    ok.append(chain_ok)

    ok.append(freshness(project))
    ok.append(person_choice(project))

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
