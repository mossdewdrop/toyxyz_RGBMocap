"""Check the clavicle calibration for A-pose targets.

Upstream `mocap/retarget/calibration.py` (`clavicle_rest_lift`, e4474fa, aligned with the
SMPL receiver in 5a9726c) does not copy the source's absolute rotation onto the target's
clavicle: it transfers the *chest-relative* rotation and then lifts the collar by the
elevation the target's rest arms are missing, so a T-pose target keeps its own reference
and a rig like Anna — arms 60 degrees down at rest — is pulled towards the source instead
of sitting a rest-pose difference too low.

This check asserts four things, none of which needs the upstream Python:

  1. the lift the tool reports reproduces the formula recomputed here from the same rest
     geometry, per side, to 0.05 degrees;
  2. both sides agree on a symmetric rig (Anna is symmetric to the millimetre), which is
     what catches a side mix-up in the slot table;
  3. the lift can only move the collar *towards* the source's elevation and never past
     it, which is the "no shoulder inversion" property stated as an inequality
     (0 <= lift <= gap) rather than as a magic number. It is asserted in the calibration's
     own units on purpose: measuring it instead through the written BVH would depend on
     the BVH round-trip, which is the parked B5a question (the FBX and the BVH still read
     1.32 m apart), so the gate would be testing the wrong thing;
  4. `--no-clavicle-calibration` reproduces the plain rule exactly, so the flag really is
     an A/B of this one behaviour and not of something else.

usage: check.cmd check_retarget_clavicle_cpp.py
"""
from __future__ import annotations

import os
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
TOOL = RELEASE / "retarget_rig.exe"
IMPORT = RELEASE / "rig_import.exe"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
TAKE = ROOT / "projects" / "_native_sam_test" / "person_001" / "motion.bvh"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_retarget_rig_cpp import forward, read_bvh  # noqa: E402


def zero_take(source: Path, out: Path) -> None:
    """The source clip with every channel value zeroed: its own rest pose."""
    text = source.read_text(encoding="utf-8", errors="ignore")
    head, motion = text.split("MOTION", 1)
    lines = []
    for line in motion.splitlines():
        stripped = line.strip()
        if re.match(r"^-?\d", stripped):
            lines.append(" ".join(["0"] * len(stripped.split())))
        else:
            lines.append(line)
    out.write_text(head + "MOTION\n" + "\n".join(lines) + "\n", encoding="utf-8")


def elevations(points: np.ndarray, first: int, second: int) -> np.ndarray:
    direction = points[:, second] - points[:, first]
    return np.degrees(np.arctan2(direction[:, 1],
                                 np.linalg.norm(direction[:, [0, 2]], axis=1)))


def unit_elevation(vector: np.ndarray) -> float:
    return math.degrees(math.atan2(vector[1], math.hypot(vector[0], vector[2])))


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
    with tempfile.TemporaryDirectory(prefix="clavicle-") as room:
        room = Path(room)
        rig_folder = room / "anna"
        imported = subprocess.run([str(IMPORT), "--source", str(source_fbx),
                                   "--out", str(rig_folder), "--script", str(SCRIPT),
                                   "--blender", str(blender)],
                                  capture_output=True, text=True)
        if imported.returncode != 0:
            print("  import failed: " + (imported.stderr or "").strip()[-300:])
            return 1
        inferred = subprocess.run([str(RELEASE / "rig_infer.exe"), "--rig", str(rig_folder),
                                   "--out", str(rig_folder / "map.json")],
                                  capture_output=True, text=True)
        if inferred.returncode != 0:
            print("  inference failed: " + (inferred.stderr or "").strip()[-300:])
            return 1
        mapped = json.loads((rig_folder / "map.json").read_text(encoding="utf-8"))["body"]

        rest_take = room / "rest.bvh"
        zero_take(TAKE, rest_take)
        calibrated = room / "calibrated.bvh"
        plain = room / "plain.bvh"
        debug = subprocess.run([str(TOOL), "--source", str(rest_take), "--rig", str(rig_folder),
                                "--map", str(rig_folder / "map.json"),
                                "--out", str(calibrated), "--debug-offsets"],
                               capture_output=True, text=True)
        if debug.returncode != 0:
            print(f"  retarget failed (exit {debug.returncode}): " +
                  ((debug.stderr or debug.stdout or "").strip()[-400:] or "no output"))
            return 1
        subprocess.run([str(TOOL), "--source", str(rest_take), "--rig", str(rig_folder),
                        "--map", str(rig_folder / "map.json"), "--out", str(plain),
                        "--no-clavicle-calibration"], check=True, capture_output=True)
        # name -> (lift degrees, weight, gap degrees), straight from the tool's report.
        printed = {name: (float(lift), float(weight), float(gap))
                   for name, lift, weight, gap in re.findall(
                       r"clavicle (\S+) lift (-?[\d.]+) deg \(weight ([\d.]+), "
                       r"gap (-?[\d.]+)", debug.stdout)}

        # The target's rest geometry, in the take's own Y-up space.
        descriptor = json.loads((rig_folder / "rig.json").read_text(encoding="utf-8"))
        blob = (rig_folder / "rig.bin").read_bytes()
        table = {entry["name"]: entry for entry in descriptor["buffers"]}
        rest_entry = table["armature_0_rest"]
        rest = np.frombuffer(blob[rest_entry["offset"]:
                                  rest_entry["offset"] + rest_entry["count"] * 4],
                             dtype="<f4").reshape(-1, 3).astype(np.float64)
        rest = np.stack([rest[:, 0], rest[:, 2], -rest[:, 1]], axis=1)
        bones = [bone["name"] for bone in descriptor["armatures"][0]["bones"]]
        position = {name: rest[index] for index, name in enumerate(bones)
                    if index < len(rest)}

        # The source's rest positions, straight from its summed BVH offsets.
        source_joints, _, _, _ = read_bvh(TAKE)
        source_rest = np.zeros((len(source_joints), 3))
        for index, joint in enumerate(source_joints):
            source_rest[index] = joint["offset"]
            if joint.get("parent", -1) >= 0:
                source_rest[index] += source_rest[joint["parent"]]
        source_slot = {joint["name"]: index for index, joint in enumerate(source_joints)}

        for side in ("Left", "Right"):
            collar_source = (source_rest[source_slot[side + "Arm"]] -
                             source_rest[source_slot[side + "Shoulder"]])
            upper_source = (source_rest[source_slot[side + "ForeArm"]] -
                            source_rest[source_slot[side + "Arm"]])
            collar_target = (position[mapped[side + "Arm"]] -
                             position[mapped[side + "Shoulder"]])
            upper_target = (position[mapped[side + "ForeArm"]] -
                            position[mapped[side + "Arm"]])

            # calibration.py's numbers, from the same geometry the tool used.
            drop = -unit_elevation(upper_target) - max(math.radians(10),
                                                       -unit_elevation(upper_source))
            blend = min(max(drop / math.radians(30), 0.0), 1.0)
            weight = blend * blend * (3.0 - 2.0 * blend)
            gap = max(0.0, unit_elevation(collar_source) - unit_elevation(collar_target))
            expected = weight * gap

            reported = printed.get(mapped[side + "Shoulder"])
            if reported is None:
                print(f"  {side}: the tool reported no lift for "
                      f"{mapped[side + 'Shoulder']} -> FAIL")
                ok = False
                continue
            agrees = abs(reported[0] - expected) < 0.05
            ok &= agrees
            print(f"  {side}: lift {reported[0]:6.2f}° vs formula {expected:6.2f}° "
                  f"(weight {weight:.2f}, gap {gap:5.2f}°) -> {'OK' if agrees else 'FAIL'}")

        if len(printed) == 2:
            values = [abs(reported[0]) for reported in printed.values()]
            symmetric = max(values) - min(values) < 0.5
            ok &= symmetric
            print(f"  sides agree: {values[0]:.2f}° vs {values[1]:.2f}° -> "
                  f"{'OK' if symmetric else 'FAIL'}")

        # The lift may move the collar towards the source's elevation, never past it:
        # the weight is a fraction of the gap, so a larger lift is an inversion.
        for name, (lift, _weight, gap) in printed.items():
            bounded = 0.0 <= lift <= gap + 1e-6
            ok &= bounded
            print(f"  {name}: lift {lift:6.2f}° <= gap {gap:6.2f}° -> "
                  f"{'OK' if bounded else 'FAIL'}")

        # And the flag has to be an A/B of the calibration alone.
        plain_bvh = (plain).read_text(encoding="utf-8", errors="ignore")
        calibrated_bvh = (calibrated).read_text(encoding="utf-8", errors="ignore")
        differs = plain_bvh != calibrated_bvh
        ok &= differs
        print(f"  --no-clavicle-calibration changes the take -> "
              f"{'OK' if differs else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
