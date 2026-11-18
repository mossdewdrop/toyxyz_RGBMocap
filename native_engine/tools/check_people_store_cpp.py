"""Diff the person manifest against `mocap/people_store.py`'s pure parts.

Covers `load_people` validation, `root_for` and `visible_runs`.

usage: runtime/python.exe native_engine/tools/check_people_store_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.people_store import load_people, root_for, visible_runs  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "project_probe.exe"


def probe(*arguments: str) -> dict:
    process = subprocess.run([str(EXE), *arguments], capture_output=True, text=True)
    fields = {}
    runs = []
    for line in process.stdout.strip().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key == "run":
            runs.append(tuple(int(piece) for piece in value.split(",")))
        else:
            fields[key] = value
    return {"rc": process.returncode, "fields": fields, "runs": runs}


def fixture(root: Path) -> None:
    clip = root / "input.mp4"
    clip.write_bytes(b"clip" * 64)
    stat = clip.stat()
    person = root / "people" / "person_0001"
    person.mkdir(parents=True, exist_ok=True)
    (person / "project.json").write_text("{}", encoding="utf-8")
    (person / "thumbnail.png").write_bytes(b"png")
    state = {"version": 1, "input": [stat.st_size, stat.st_mtime_ns],
             "people": [{"id": 1, "color": "#b5b5b5",
                         "preview": "people/person_0001/thumbnail.png",
                         "takes": [{"project": "people/person_0001"}]}]}
    (root / "people.json").write_text(json.dumps(state), encoding="utf-8")


def write_record(root: Path, record: dict) -> None:
    (root / "people.json").write_text(json.dumps(record), encoding="utf-8")


def stale(root: Path) -> None:
    record = json.loads((root / "people.json").read_text())
    record["input"] = [record["input"][0], record["input"][1] + 1]
    write_record(root, record)


def bad_version(root: Path) -> None:
    record = json.loads((root / "people.json").read_text())
    record["version"] = 2
    write_record(root, record)


def duplicate(root: Path) -> None:
    record = json.loads((root / "people.json").read_text())
    record["people"].append(dict(record["people"][0]))
    write_record(root, record)


def bad_color(root: Path) -> None:
    record = json.loads((root / "people.json").read_text())
    record["people"][0]["color"] = "b5b5b5"
    write_record(root, record)


def escaping(root: Path) -> None:
    record = json.loads((root / "people.json").read_text())
    record["people"][0]["takes"][0]["project"] = "../elsewhere"
    write_record(root, record)


def load_case(name: str, mutate=None) -> bool:
    cpp_root = Path(tempfile.mkdtemp(prefix="people_cpp_"))
    ref_root = Path(tempfile.mkdtemp(prefix="people_ref_"))
    for root in (cpp_root, ref_root):
        fixture(root)
        if mutate is not None:
            mutate(root)
    result = probe("--op", "people", "--path", str(cpp_root))
    try:
        expected = load_people(ref_root)
        error = None
    except (ValueError, KeyError, TypeError) as failure:
        expected = None
        error = str(failure)
    if error is not None:
        ok = result["rc"] != 0 and result["fields"].get("error") == error
    elif expected is None:
        ok = result["rc"] == 0 and result["fields"].get("found") == "0"
    else:
        ok = (result["rc"] == 0 and result["fields"].get("found") == "1"
              and int(result["fields"]["people"]) == len(expected["people"]))
    print(f"  {name}: cpp={result['fields'].get('error') or result['fields']} "
          f"python={error or 'ok'} -> {'OK' if ok else 'FAIL'}")
    return ok


def group_case(name: str, manifest: dict) -> bool:
    cpp_root = Path(tempfile.mkdtemp(prefix="group_cpp_"))
    ref_root = Path(tempfile.mkdtemp(prefix="group_ref_"))
    for root in (cpp_root, ref_root):
        (root / "people" / "person_0001").mkdir(parents=True, exist_ok=True)
    result = probe("--op", "group", "--path", str(cpp_root / "people" / "person_0001"),
                   "--payload", json.dumps(manifest))
    try:
        expected = str(root_for(ref_root / "people" / "person_0001", manifest))
        error = None
    except ValueError as failure:
        expected = None
        error = str(failure)
    if error is not None:
        ok = result["rc"] != 0 and result["fields"].get("error") == error
    else:
        ok = (result["rc"] == 0
              and Path(result["fields"]["path"]).relative_to(cpp_root)
              == Path(expected).relative_to(ref_root))
    print(f"  {name}: cpp={result['fields'].get('error') or result['fields'].get('path')} "
          f"python={(expected or error).replace(str(ref_root), '<root>')} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def runs_case(name: str, indices, first: int, end: int) -> bool:
    result = probe("--op", "runs", "--payload", ",".join(str(value) for value in indices),
                   "--start", str(first), "--end", str(end))
    expected = [tuple(pair) for pair in visible_runs(indices, 30.0, first, end)]
    ok = result["rc"] == 0 and result["runs"] == expected
    print(f"  {name}: cpp={result['runs']} python={expected} -> {'OK' if ok else 'FAIL'}")
    return ok


def native_fixture(root: Path) -> None:
    """Exactly what `people_stage --write` produces, receipt included."""
    clip = root / "input.mp4"
    clip.write_bytes(b"clip" * 64)
    stat = clip.stat()
    person = root / "people" / "person_0001"
    person.mkdir(parents=True, exist_ok=True)
    (person / "project.json").write_text("{}", encoding="utf-8")
    (root / "people.json").write_text(json.dumps({
        "version": 1,
        "input": [stat.st_size, stat.st_mtime_ns],
        "people": [{"id": 1, "name": "Person 1", "color": "#7fa8d8", "checked": True,
                    "first": 0, "last": 12, "observations": 12,
                    "preview": "people/person_0001", "takes": []}],
        "observations": "people/observations.npz",
        "active": 1,
        "method": "BoT-SORT + OSNet x0.25 MSMT17",
        "max_gap_seconds": 0.5,
    }), encoding="utf-8")


def writer_case(name: str, mutate=None) -> bool:
    """The contract has to hold in both directions: our writer, both readers."""
    cpp_root = Path(tempfile.mkdtemp(prefix="writer_cpp_"))
    ref_root = Path(tempfile.mkdtemp(prefix="writer_ref_"))
    for root in (cpp_root, ref_root):
        native_fixture(root)
        if mutate is not None:
            mutate(root)
    result = probe("--op", "people", "--path", str(cpp_root))
    try:
        expected = load_people(ref_root)
        error = None
    except (ValueError, KeyError, TypeError) as failure:
        expected = None
        error = str(failure)
    if error is not None:
        ok = result["rc"] != 0 and result["fields"].get("error") == error
    else:
        ok = (result["rc"] == 0 and result["fields"].get("found") == "1"
              and int(result["fields"]["people"]) == len(expected["people"]))
    print(f"  {name}: cpp={result['fields'].get('error') or result['fields']} "
          f"python={error or 'ok'} -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ok = []
    ok.append(writer_case("stage-written manifest"))
    ok.append(writer_case("stage-written, stale clip", stale))
    ok.append(load_case("valid manifest"))
    ok.append(load_case("stale receipt", stale))
    ok.append(load_case("bad version", bad_version))
    ok.append(load_case("duplicate identity", duplicate))
    ok.append(load_case("bad colour", bad_color))
    ok.append(load_case("escaping take", escaping))
    ok.append(group_case("group root", {"people_root": "../.."}))
    ok.append(group_case("no group", {}))
    ok.append(group_case("group is self", {"people_root": "."}))
    ok.append(group_case("group escapes", {"people_root": ".."}))
    ok.append(runs_case("single run", list(range(0, 12)), 0, 12))
    ok.append(runs_case("gap splits", [0, 1, 2, 3, 4, 20, 21, 22, 23, 24], 0, 30))
    ok.append(runs_case("clipped range", list(range(4, 20)), 8, 16))
    ok.append(runs_case("too short", [0, 1, 40, 41, 42, 43], 0, 60))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
