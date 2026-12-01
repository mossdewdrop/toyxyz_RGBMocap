"""Diff the project storage primitives against `mocap/storage.py` + `people_store.py`.

usage: runtime/python.exe native_engine/tools/check_project_cpp.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.people_store import media_receipt, safe_child  # noqa: E402
from mocap.storage import atomic_json, project_key  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "project_probe.exe"


def probe(*arguments: str) -> dict:
    process = subprocess.run([str(EXE), *arguments], capture_output=True, text=True)
    lines = [line for line in process.stdout.strip().splitlines() if line]
    fields = {}
    for line in lines:
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key] = value
    return {"rc": process.returncode, "fields": fields,
            "line": " ".join(lines)}


def receipt_case(name: str, size: int) -> bool:
    work = Path(tempfile.mkdtemp(prefix="project_"))
    path = work / "input.mp4"
    path.write_bytes(bytes((index * 37 + 11) & 0xFF for index in range(size)))
    result = probe("--op", "stat", "--path", str(path))
    stat = path.stat()
    ok = (result["rc"] == 0 and int(result["fields"]["size"]) == stat.st_size
          and int(result["fields"]["modified"]) == stat.st_mtime_ns)
    print(f"  {name}: cpp={result['line']} python=[{stat.st_size}, {stat.st_mtime_ns}] "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def digest_case(name: str, size: int) -> bool:
    work = Path(tempfile.mkdtemp(prefix="project_"))
    path = work / "input.mp4"
    path.write_bytes(bytes((index * 91 + 7) & 0xFF for index in range(size)))
    result = probe("--op", "sha256", "--path", str(path))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    ok = result["rc"] == 0 and result["fields"]["digest"] == expected
    print(f"  {name}: {expected[:16]}... -> {'OK' if ok else 'FAIL'}")
    return ok


def key_case(name: str, start: float, end: float) -> bool:
    root = Path(tempfile.mkdtemp(prefix="project_"))
    source = root / "clip.mp4"
    source.write_bytes(b"payload" * 32)
    result = probe("--op", "key", "--path", str(source), "--start", f"{start:.6f}",
                   "--end", f"{end:.6f}")
    expected = project_key(source, start, end)
    ok = result["rc"] == 0 and result["fields"]["key"] == expected
    print(f"  {name}: cpp={result['fields'].get('key')} python={expected} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def media_case() -> bool:
    root = Path(tempfile.mkdtemp(prefix="project_"))
    (root / "input.mp4").write_bytes(b"x" * 1234)
    result = probe("--op", "stat", "--path", str(root / "input.mp4"))
    expected = media_receipt(root)
    ok = (result["rc"] == 0 and int(result["fields"]["size"]) == expected[0]
          and int(result["fields"]["modified"]) == expected[1])
    print(f"  media receipt: cpp={result['line']} python={expected} -> {'OK' if ok else 'FAIL'}")
    return ok


def atomic_case() -> bool:
    cpp_root = Path(tempfile.mkdtemp(prefix="project_cpp_"))
    ref_root = Path(tempfile.mkdtemp(prefix="project_ref_"))
    payload = {"version": 1, "fps": 30.0, "floor": -0.72, "auto_floor": False,
               "nested": {"names": ["a", "b"], "empty": [], "flag": True}, "none": None}
    result = probe("--op", "write", "--out", str(cpp_root / "manifest.json"),
                   "--payload", json.dumps(payload))
    atomic_json(ref_root / "manifest.json", payload)
    written = json.loads((cpp_root / "manifest.json").read_text(encoding="utf-8"))
    expected = json.loads((ref_root / "manifest.json").read_text(encoding="utf-8"))
    ok = result["rc"] == 0 and written == expected
    print(f"  atomic json: equal={written == expected} -> {'OK' if ok else 'FAIL'}")
    return ok


def stage_case() -> bool:
    root = Path(tempfile.mkdtemp(prefix="project_"))
    manifest = root / "project.json"
    manifest.write_text(json.dumps({"fps": 30.0, "frames": 12, "name": "take",
                                    "stages": {"people": {"status": "complete",
                                                          "elapsed": 1.5}}}), encoding="utf-8")
    first = probe("--op", "stage", "--path", str(manifest), "--stage", "correct",
                  "--status", "running")
    second = probe("--op", "stage", "--path", str(manifest), "--stage", "correct",
                   "--status", "failed", "--message", "boom", "--elapsed", "2.25")
    state = json.loads(manifest.read_text(encoding="utf-8"))
    ok = (first["rc"] == 0 and second["rc"] == 0
          and state["fps"] == 30.0 and state["frames"] == 12 and state["name"] == "take"
          and state["stages"]["people"] == {"status": "complete", "elapsed": 1.5}
          and state["stages"]["correct"] == {"status": "failed", "elapsed": 2.25,
                                             "error": "boom"})
    print(f"  stage record: preserved={ok} stages={state.get('stages')} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def child_case(name: str, relative: str) -> bool:
    root = Path(tempfile.mkdtemp(prefix="project_"))
    (root / "people" / "person_0001").mkdir(parents=True)
    result = probe("--op", "child", "--root", str(root), "--path", relative)
    try:
        expected = str(safe_child(root, relative))
        error = None
    except ValueError as failure:
        expected = None
        error = str(failure)
    if error is not None:
        ok = result["rc"] != 0 and result["fields"].get("error") == error
    else:
        ok = result["rc"] == 0 and Path(result["fields"]["path"]) == Path(expected)
    print(f"  {name}: cpp={result['line']} python={expected or error} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ok = []
    for size in (0, 1, 55, 56, 63, 64, 65, 1000, 1 << 20):
        ok.append(digest_case(f"sha256 {size}B", size))
    for size in (0, 4096):
        ok.append(receipt_case(f"receipt {size}B", size))
    ok.append(media_case())
    ok.append(key_case("cache key", 0.0, 12.5))
    ok.append(key_case("cache key rounded", 1.0 / 3.0, 7.0 / 3.0))
    ok.append(atomic_case())
    ok.append(stage_case())
    ok.append(child_case("nested child", "people/person_0001"))
    # The sample has to be absolute on the host this runs on: on POSIX "C:/Windows" is a plain
    # relative name, and the case would quietly stop exercising the rejection.
    ok.append(child_case("absolute path", "C:/Windows" if os.name == "nt" else "/etc"))
    ok.append(child_case("escaping path", "../outside"))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
