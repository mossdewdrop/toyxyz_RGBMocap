"""The retargeted FBX, read back by Blender.

B5's acceptance is "Anna exports to FBX and re-imports in Blender with bone count, names,
hierarchy and animated endpoints intact", and nothing executed it: `check_retarget_rig_cpp.py`
compares the written FBX with the BVH of the same take through *our* parsers, which is the same
blindness that hid the leg defect for a round.

Bone *positions* cannot be compared this way — the importer re-derives a head from its own roll
and length, which is why `fbx_probe_positions.py` was abandoned — but a bone's name, its parent and
whether the file carries an animation are facts about the file. Measured 2026-11-29: the take
imports as `CharacterRetarget` with the 149 descriptor joints plus one `<bone>_end` per leaf (99 of
them, an importer convention rather than a file defect), and one action over frames 1-12.

usage: check.cmd check_retarget_fbx_import.py
"""
from __future__ import annotations

import os
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
TOOL = RELEASE / "retarget_rig.exe"
IMPORT = RELEASE / "rig_import.exe"
INFER = RELEASE / "rig_infer.exe"
PROBE = ROOT / "native_engine" / "tools" / "fbx_armature_probe.py"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
TAKE = ROOT / "projects" / "_native_sam_test" / "person_001" / "motion.bvh"


def probe_json(text: str) -> dict | None:
    """The probe's report, which Blender's own output shares a line with."""
    index = text.find('{"armature"')
    if index < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[index:])
    except ValueError:
        return None
    return value


def main() -> int:
    for path, what in ((TOOL, "retarget_rig"), (IMPORT, "rig_import"), (INFER, "rig_infer"),
                       (PROBE, "fbx_armature_probe.py")):
        if not path.is_file():
            print(f"  skipped: {what} is not built")
            return 0
    if not TAKE.is_file():
        print(f"  skipped: no source take at {TAKE}")
        return 0
    if not FIXTURE.is_dir() or not (FIXTURE / "Anna - Regular.FBX").is_file():
        print("  skipped: the local fixture is absent")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_path import locate

    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0

    room = Path(tempfile.mkdtemp(prefix="retarget-fbx-import-"))
    ok = True
    try:
        rig_folder = room / "anna"
        imported = subprocess.run([str(IMPORT), "--source", str(FIXTURE / "Anna - Regular.FBX"),
                                   "--out", str(rig_folder), "--script", str(SCRIPT),
                                   "--blender", str(blender)], capture_output=True, text=True)
        if imported.returncode != 0:
            print("  import failed: " + (imported.stderr or "").strip()[-300:])
            return 1
        subprocess.run([str(INFER), "--rig", str(rig_folder),
                        "--out", str(rig_folder / "map.json")], check=True, capture_output=True)
        descriptor = json.loads((rig_folder / "rig.json").read_text(encoding="utf-8"))
        bones = descriptor["armatures"][0]["bones"]

        take = room / "motion.fbx"
        result = subprocess.run([str(TOOL), "--source", str(TAKE), "--rig", str(rig_folder),
                                 "--map", str(rig_folder / "map.json"),
                                 "--out", str(room / "motion.bvh"), "--out-fbx", str(take)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  retarget failed (exit {result.returncode}): " +
                  ((result.stderr or result.stdout or "").strip()[-400:] or "no output"))
            return 1

        read = subprocess.run([str(blender), "--background", "--factory-startup",
                               "--disable-autoexec", "--python-exit-code", "1",
                               "--python", str(PROBE), "--", str(take)],
                              capture_output=True, text=True)
        report = probe_json((read.stdout or "") + (read.stderr or ""))
        if report is None:
            print("  Blender reported no armature: " +
                  (read.stderr or read.stdout or "").strip()[-300:])
            return 1

        # `<bone>_end` is the importer's leaf marker, not a bone of the take.
        reimported = [bone for bone in report["bones"]
                      if not bone["name"].endswith("_end")]
        counted = len(reimported) == len(bones)
        ok &= counted
        print(f"  bones on re-import: {len(reimported)} of {len(bones)} in the descriptor "
              f"({len(report['bones']) - len(reimported)} leaf markers) -> "
              f"{'OK' if counted else 'FAIL'}")

        wrong = [(index, bone["name"], bone["parent"],
                  bones[index]["name"] if index < len(bones) else "-",
                  bones[index]["parent"] if index < len(bones) else -1)
                 for index, bone in enumerate(reimported)
                 if index >= len(bones) or bone["name"] != bones[index]["name"]
                 or bone["parent"] != (bones[bones[index]["parent"]]["name"]
                                       if bones[index]["parent"] >= 0 else None)]
        ok &= not wrong
        print(f"  names and hierarchy match the descriptor -> {'OK' if not wrong else 'FAIL'}")
        for index, got, parent, want, want_parent in wrong[:3]:
            print(f"    #{index}: {got}/{parent} vs {want}/{want_parent}")

        actions = report["actions"]
        # The take is 12 frames; Blender numbers them from 1.
        animated = (len(actions) == 1 and actions[0]["curves"] > 0
                    and actions[0]["frames"] == [1.0, 12.0])
        ok &= animated
        summary = (f"{len(actions)} action(s), "
                   + ", ".join(f"{a['name']}: {a['curves']} curves over {a['frames']}"
                               for a in actions) if actions else "no action")
        print(f"  animation: {summary} -> {'OK' if animated else 'FAIL'}")

        # A still rig would pass everything above, so pin that the take *moves* and that the bone
        # which moves most is the skeleton's root: FBX node translations are local, so the root
        # carries the travel and its children stay put. Measured 2026-11-29: `jnt_000` moves 0.190 m
        # and the next-largest mover is 0.000 — which is exactly the shape of the file this checks.
        root_name = next((bone["name"] for bone in bones if bone["parent"] < 0), "jnt_000")
        movers = actions[0].get("movers", []) if actions else []
        moving = bool(movers) and movers[0][0] == root_name and movers[0][1] > 0.005
        ok &= moving
        print(f"  the largest movers on re-import: "
              f"{', '.join(f'{name} {span:.3f} m' for name, span in movers) or 'none'} -> "
              f"{'OK' if moving else 'FAIL'}")
    finally:
        shutil.rmtree(room, ignore_errors=True)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
