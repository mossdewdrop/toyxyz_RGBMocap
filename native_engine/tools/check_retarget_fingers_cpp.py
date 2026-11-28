"""Finger chains are sampled, not copied joint-for-joint.

The source always has three phalanges per finger; an imported character may have one,
two or three. `retarget_rig` gives each target bone the source rotation at its own place
on the arc — first to first and last to last — so a two-bone finger carries the source's
first phalanx on its proximal bone and phalanges two and three *composed* on its distal
one, and a one-bone finger carries the whole chain. Nothing is stretched and the fingertip
ends in the source fingertip's frame.

This check recomputes that sampling from the saved map and compares it with the tool's own
binding report, per chain and per side:

  * every mapped finger bone is driven, and the count matches the map;
  * each chain's bindings are monotonic along the arc (no phalanx is skipped backwards);
  * a chain of n bones samples phalanx 1 and phalanx 3 at its ends, which is the rule the
    design states, and a full three-bone chain samples 1, 2, 3;
  * slots the map leaves empty are counted and reported rather than silently dropped.

Usage: check.cmd check_retarget_fingers_cpp.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
TOOL = RELEASE / "retarget_rig.exe"
IMPORT = RELEASE / "rig_import.exe"
INFER = RELEASE / "rig_infer.exe"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(r"U:\toyxyz_RGBMocap\example_data\Anna")
TAKE = ROOT / "projects" / "_native_sam_test" / "person_001" / "motion.bvh"
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def expected_bindings(fingers: dict) -> dict[str, tuple[str, int]]:
    """Target bone -> (source slot, phalanx index), the rule re-derived from the map."""
    out: dict[str, tuple[str, int]] = {}
    for side in ("Left", "Right"):
        for finger in FINGERS:
            slots = [f"{side}Hand{finger}{index}" for index in (1, 2, 3)]
            bones = [(slot, fingers.get(slot)) for slot in slots]
            mapped = [(slot, name) for slot, name in bones if name]
            count = len(mapped)
            for index, (slot, name) in enumerate(mapped):
                pick = 2 if count == 1 else round(2.0 * index / (count - 1))
                out[name] = (f"{side}Hand{finger}{pick + 1}", pick)
    return out


def main() -> int:
    if not TOOL.is_file() or not IMPORT.is_file() or not TAKE.is_file():
        print("  skipped: retarget_rig, rig_import or the source take is absent")
        return 0
    source_fbx = FIXTURE / "Anna - Regular.FBX"
    if not source_fbx.is_file():
        print("  skipped: the Anna fixture is absent")
        return 0
    from blender_path import locate

    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0

    ok = True
    with tempfile.TemporaryDirectory(prefix="fingers-") as folder:
        room = Path(folder)
        rig_folder = room / "anna"
        imported = subprocess.run([str(IMPORT), "--source", str(source_fbx),
                                   "--out", str(rig_folder), "--script", str(SCRIPT),
                                   "--blender", str(blender)],
                                  capture_output=True, text=True)
        if imported.returncode != 0:
            print("  import failed: " + (imported.stderr or "").strip()[-300:])
            return 1
        subprocess.run([str(INFER), "--rig", str(rig_folder),
                        "--out", str(rig_folder / "map.json")],
                       check=True, capture_output=True)
        mapped = json.loads((rig_folder / "map.json").read_text(encoding="utf-8"))
        fingers = mapped["fingers"]

        result = subprocess.run([str(TOOL), "--source", str(TAKE), "--rig", str(rig_folder),
                                 "--map", str(rig_folder / "map.json"),
                                 "--out", str(room / "motion.bvh"), "--debug-offsets"],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print("  retarget failed: " + (result.stderr or "").strip()[-400:])
            return 1
        reported = dict(re.findall(r"debug: finger (\S+) <- (\S+)", result.stdout))
        summary = re.search(r"fingers: (\d+) bones driven, (\d+) slots unmapped", result.stdout)
        if summary is None:
            print("  the tool reported no finger summary -> FAIL")
            return 1
        driven, unmapped = int(summary.group(1)), int(summary.group(2))

        wanted = expected_bindings(fingers)
        mapped_slots = sum(1 for name in fingers.values() if name)
        counts = (driven == len(wanted) == mapped_slots,
                  unmapped == 30 - mapped_slots)
        ok &= all(counts)
        print(f"  driven {driven} bones for {mapped_slots} mapped slots, "
              f"{unmapped} unmapped -> {'OK' if all(counts) else 'FAIL'}")

        wrong = []
        for name, (slot, _pick) in wanted.items():
            got = reported.get(name)
            if got != slot:
                wrong.append(f"{name}: {got} != {slot}")
        ok &= not wrong
        print(f"  every chain samples the source at its own place -> "
              f"{'OK' if not wrong else 'FAIL'}")
        for line in wrong[:4]:
            print("    " + line)

        # Ends of each chain: a multi-bone chain starts on phalanx 1 and ends on phalanx
        # 3, and a one-bone chain carries the whole thing (phalanx 3). This is the
        # property the fingertip depends on, stated separately from the per-bone table.
        ends = []
        for side in ("Left", "Right"):
            for finger in FINGERS:
                slots = [f"{side}Hand{finger}{index}" for index in (1, 2, 3)]
                names = [fingers.get(slot) for slot in slots]
                chain = [name for name in names if name]
                if not chain:
                    continue
                if reported.get(chain[-1]) != f"{side}Hand{finger}3":
                    ends.append(f"{side} {finger}: distal off 3")
                if len(chain) > 1 and reported.get(chain[0]) != f"{side}Hand{finger}1":
                    ends.append(f"{side} {finger}: proximal off 1")
        ok &= not ends
        print(f"  every chain ends on phalanx 3 and starts on 1 when it has two bones -> "
              f"{'OK' if not ends else 'FAIL'}")
        for line in ends[:4]:
            print("    " + line)

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
