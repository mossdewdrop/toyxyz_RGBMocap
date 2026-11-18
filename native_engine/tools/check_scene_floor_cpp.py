"""Diff the shared floor configuration against `mocap/scene_floor.py`.

Every case runs the same operation on two temporary roots, one through the C++
probe and one through the reference, then compares the returned options and the
bytes of the record they leave behind.

usage: runtime/python.exe native_engine/tools/check_scene_floor_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.scene_floor import ensure_config, read_config, save_config  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"


def probe(root: Path, op: str, auto: bool = True, floor: float = 0.0, mode: str = "flat",
          keep: bool = False) -> tuple[dict, str]:
    work = Path(tempfile.mkdtemp(prefix="scene_floor_"))
    np_save = {"root": str(root), "op": op, "auto_floor": float(auto), "floor": float(floor),
               "mode": mode, "keep_going": 1.0 if keep else 0.0}
    import numpy as np

    np.savez(work / "in.npz", **np_save)
    process = subprocess.run([str(EXE), "--scene-floor", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    line = process.stdout.strip().splitlines()[0] if process.stdout.strip() else ""
    options = None
    found = False
    if process.returncode == 0 and (work / "out.npz").exists():
        with np.load(work / "out.npz") as archive:
            values = archive["options"]
        options = {"auto_floor": bool(values[0]), "floor": float(values[1]),
                   "mode": "multi_level" if values[2] else "flat"}
        found = bool(values[3])
    return {"options": options, "found": found, "rc": process.returncode, "line": line}


def stored(root: Path):
    path = root / "scene_floor.json"
    return json.loads(path.read_text()) if path.exists() else None


def case(name: str, op: str, *, auto: bool = True, floor: float = 0.0, mode: str = "flat",
         fixture=None, expect_error: bool = False) -> bool:
    cpp_root = Path(tempfile.mkdtemp(prefix="floor_cpp_"))
    ref_root = Path(tempfile.mkdtemp(prefix="floor_ref_"))
    if fixture is not None:
        fixture(cpp_root)
        fixture(ref_root)
    result = probe(cpp_root, op, auto=auto, floor=floor, mode=mode)
    failure = None
    try:
        if op == "save":
            reference = save_config(ref_root, {"auto_floor": auto, "floor": floor, "mode": mode})
        elif op == "ensure":
            reference = ensure_config(ref_root)
        else:
            reference = read_config(ref_root)
    except ValueError as error:
        reference = None
        failure = str(error)
    recorded = stored(cpp_root)
    expected = stored(ref_root) if op in ("save", "ensure") else None
    options = result["options"]
    cpp_failed = result["rc"] != 0
    if expect_error:
        ok = cpp_failed and failure is not None and recorded is None
    elif failure is not None:
        ok = cpp_failed
    elif reference is None:
        ok = not cpp_failed and not result["found"] and recorded is None
    else:
        want = reference.get("mode", "flat")
        ok = (not cpp_failed and options is not None
              and options["auto_floor"] == bool(reference["auto_floor"])
              and abs(options["floor"] - float(reference["floor"])) < 1e-12
              and options["mode"] == want
              and (op == "read" or recorded == expected))
    print(f"  {name}: cpp={options} ref={reference} "
          f"error={failure or ''} -> {'OK' if ok else 'FAIL'}")
    return ok


def write_record(root: Path, record: dict) -> None:
    (root / "scene_floor.json").write_text(json.dumps(record), encoding="utf-8")


def migrate_fixture(root: Path) -> None:
    (root / "people_scene.json").write_text(json.dumps({"anchor": "people/person_0001"}),
                                            encoding="utf-8")
    person = root / "people" / "person_0001"
    person.mkdir(parents=True, exist_ok=True)
    (person / "project.json").write_text(
        json.dumps({"fps": 30.0, "correction": {"auto_floor": False, "floor": -0.72,
                                                "mode": "multi_level"}}), encoding="utf-8")


def escaped_fixture(root: Path) -> None:
    (root / "people_scene.json").write_text(json.dumps({"anchor": "../outside"}), encoding="utf-8")


def main() -> int:
    ok = []
    ok.append(case("missing record", "read"))
    ok.append(case("automatic", "save"))
    ok.append(case("manual height", "save", auto=False, floor=-0.75))
    ok.append(case("multi level", "save", mode="multi_level"))
    ok.append(case("ensure migrates", "ensure", fixture=migrate_fixture))
    ok.append(case("ensure default", "ensure"))
    ok.append(case("escaping anchor", "ensure", fixture=escaped_fixture))
    ok.append(case("existing record", "read", fixture=lambda root: write_record(
        root, {"version": 1, "auto_floor": False, "floor": -0.4})))
    ok.append(case("bad version", "read", fixture=lambda root: write_record(root, {"version": 2})))
    ok.append(case("malformed", "read", fixture=lambda root: write_record(root, {"version": 1,
                                                                                 "floor": "x"})))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
