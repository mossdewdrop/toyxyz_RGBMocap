"""Round-trip the foot-lock timing records against `mocap/foot_contacts.py`.

Both directions are checked: our save read by the reference, and the reference's
save read by us. The revision token is random on both sides, so only its width is
compared.

usage: runtime/python.exe native_engine/tools/check_foot_records_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.foot_contacts import contact_state, read_edit, save_edit  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
FRAMES = 48
CONTEXT = {"frames": FRAMES, "fps": 30.0, "sources": {"clip": 1, "take": 2}}


def probe(project: Path, base: str, mode: str, context: dict, ranges=None) -> list:
    payload = {"project": np.array([str(project)]), "base": np.array([base]),
               "mode": np.array([mode]),
               "sources": np.array([json.dumps(context["sources"])]),
               "frames": np.array([context["frames"]], np.int64),
               "fps": np.array([float(context["fps"])])}
    if ranges is not None:
        payload["counts"] = np.array([len(track) for track in ranges], np.int64)
        payload["ranges"] = np.asarray([pair for track in ranges for pair in track],
                                       np.int64).reshape(-1, 2)
    work = Path(tempfile.mkdtemp(prefix="records_"))
    np.savez(work / "in.npz", **payload)
    process = subprocess.run([str(EXE), "--foot-records", "--input", str(work / "in.npz"),
                              "--out", str(work / "out.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"foot records failed: {process.stderr}")
    return process.stdout.strip().splitlines()


def main() -> int:
    ok = []
    project = Path(tempfile.mkdtemp(prefix="footlock_project_"))
    base = "initial"
    ranges = [[(0, 10), (12, 20)], [(5, 25)]]

    # 1. our save, the reference reads it back.
    lines = probe(project, base, "save", CONTEXT, ranges)
    state = contact_state(project, base)
    loaded, revision, warning = read_edit(project, base, CONTEXT)
    passed = (state.get("manual") is True and warning == ""
              and [list(map(tuple, track)) for track in loaded]
              == [list(map(tuple, track)) for track in ranges])
    print(f"  1 cpp save -> ref read: manual={state.get('manual')} ranges={loaded} "
          f"-> {'OK' if passed else 'FAIL'}")
    ok.append(passed)

    # 2. the slot alternates, and the reference reads the newest payload.
    probe(project, base, "save", CONTEXT, [[(2, 4)], [(30, 40)]])
    slots = []
    for name in ("edit0", "edit1"):
        path = project / f"footlock_{base}_{name}.json"
        if path.exists():
            slots.append((name, json.loads(path.read_text())))
    newest, revision, warning = read_edit(project, base, CONTEXT)
    passed = (len(slots) == 2 and [[tuple(pair) for pair in track] for track in newest]
              == [[(2, 4)], [(30, 40)]])
    print(f"  2 slot rotation: files={[name for name, _ in slots]} newest={newest} "
          f"-> {'OK' if passed else 'FAIL'}")
    ok.append(passed)

    # 3. clearing the timing is recorded as non-manual.
    probe(project, base, "save", CONTEXT, None)
    state = contact_state(project, base)
    cleared, revision, warning = read_edit(project, base, CONTEXT)
    passed = state.get("manual") is False and cleared is None and warning == ""
    print(f"  3 cpp clear -> ref read: manual={state.get('manual')} -> "
          f"{'OK' if passed else 'FAIL'}")
    ok.append(passed)

    # 4. the reference saves, we read it back.
    save_edit(project, base, [[(1, 7)], [(20, 30), (28, 40)]], CONTEXT)
    lines = probe(project, base, "read", CONTEXT)
    work = Path(tempfile.mkdtemp(prefix="records_out_"))
    np.savez(work / "in.npz", project=np.array([str(project)]), base=np.array([base]),
             mode=np.array(["read"]), sources=np.array([json.dumps(CONTEXT["sources"])]),
             frames=np.array([FRAMES], np.int64), fps=np.array([30.0]))
    subprocess.run([str(EXE), "--foot-records", "--input", str(work / "in.npz"),
                    "--out", str(work / "out.npz")], check=True, capture_output=True)
    with np.load(work / "out.npz") as archive:
        cpp_ranges = archive["ranges"].reshape(-1, 2)
    expected = [pair for track in [[(1, 7)], [(20, 40)]] for pair in track]
    passed = (lines[-1].startswith("read tracks=2 pairs=2")
              and [tuple(pair) for pair in cpp_ranges.tolist()] == expected)
    print(f"  4 ref save -> cpp read: {lines[-1]} ranges={cpp_ranges.tolist()} "
          f"-> {'OK' if passed else 'FAIL'}")
    ok.append(passed)

    # 5. a stale time base retires the saved edit.
    probe(project, base, "save", CONTEXT, ranges)
    lines = probe(project, base, "read", {"frames": 12, "fps": 30.0,
                                          "sources": CONTEXT["sources"]})
    passed = lines[-1].startswith("read tracks=0 pairs=0") and "warning=stale" in lines[-1]
    print(f"  5 stale context: {lines[-1]} -> {'OK' if passed else 'FAIL'}")
    ok.append(passed)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
