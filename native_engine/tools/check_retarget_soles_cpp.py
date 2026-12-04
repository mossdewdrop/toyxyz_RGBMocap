"""Gate the soles of a retargeted character.

B4's acceptance has two halves. The forward-kinematics half is
`check_retarget_rig_cpp.py`; this is the other one, *"whole-body sole penetration
≤ 2 mm across the take"*, which the plan promised and nobody wrote — noted as missing
in the 2026-11-28 handover because the take that existed then floated a third of a
metre, so any threshold would have measured nothing.

The metric is bone-relative, which is what makes it measurable without skinning the
character: the feet are the bones with the lowest rest positions, so a take whose feet
stay at least their rest height (minus the 2 mm) cannot push the soles under the floor.
Measuring the *mesh* would need the character's skinned vertices per frame, and
`export_mesh` writes the SMPL body, not the character.

`forward()` composes Euler ZXY, which is the order this tool writes the character's
channels in (`bvh::Joint::rotation_channels`), so it reads this file as written.

usage: check.cmd check_retarget_soles_cpp.py
"""
from __future__ import annotations

import os
import importlib.util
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
PENETRATION = 0.002   # metres; B4's acceptance
FOOT_BONES = 6        # the bones lowest in the rest pose are the ankles and toes


def rig_helpers():
    spec = importlib.util.spec_from_file_location(
        "check_retarget_rig", ROOT / "native_engine" / "tools" / "check_retarget_rig_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rest_world(joints) -> np.ndarray:
    """The bind pose: the offsets accumulated down the hierarchy, no rotation."""
    out = np.zeros((len(joints), 3), dtype=float)
    for index, joint in enumerate(joints):
        parent = joint["parent"]
        out[index] = np.array(joint["offset"], dtype=float) + (out[parent] if parent >= 0 else 0.0)
    return out


def main() -> int:
    for path, what in ((TOOL, "retarget_rig"), (IMPORT, "rig_import"), (SCRIPT, "rig_import.py")):
        if not path.is_file():
            print(f"  skipped: {what} is not built")
            return 0
    if not TAKE.is_file():
        print(f"  skipped: no source take at {TAKE}")
        return 0
    if not FIXTURE.is_dir():
        print("  skipped: the local fixture is absent")
        return 0
    source_fbx = FIXTURE / "Anna - Regular.FBX"
    if not source_fbx.is_file():
        print("  skipped: the fixture has no Regular FBX")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_path import locate

    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0

    helpers = rig_helpers()
    room = Path(tempfile.mkdtemp(prefix="retarget-soles-"))
    rig_folder = room / "anna"
    imported = subprocess.run([str(IMPORT), "--source", str(source_fbx), "--out", str(rig_folder),
                               "--script", str(SCRIPT), "--blender", str(blender)],
                              capture_output=True, text=True)
    if imported.returncode != 0:
        print("  import failed: " + (imported.stderr or "").strip()[-300:])
        return 1
    out = room / "motion.bvh"
    result = subprocess.run([str(TOOL), "--source", str(TAKE), "--rig", str(rig_folder),
                             "--out", str(out)], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  retarget failed (exit {result.returncode}): " +
              ((result.stderr or result.stdout or "").strip()[-400:] or "no output"))
        return 1

    joints, frames, frame_time, values = helpers.read_bvh(out)
    world = helpers.forward(joints, values)
    rest = rest_world(joints)

    # Feet are the lowest bones at rest *excluding the root*, which this rig normalises to
    # the origin: including it would make the measurement read the root's own height.
    candidates = [index for index, joint in enumerate(joints) if joint["parent"] >= 0]
    order = np.array(sorted(candidates, key=lambda index: rest[index, 1])[:FOOT_BONES])
    feet = ", ".join(f"{joints[index]['name']}@{rest[index, 1]:.3f}" for index in order)
    print(f"  take: {len(joints)} bones, {frames} frames at {frame_time:.6f} s; the lowest "
          f"{FOOT_BONES} at rest (root excluded): {feet}")

    rest_low = float(rest[order, 1].min())
    per_frame = world[:, order, 1]
    low = float(per_frame.min())
    worst_frame = int(np.unravel_index(np.argmin(per_frame), per_frame.shape)[0])
    print(f"  lowest foot bone: rest {rest_low:.4f} m, take {low:.4f} m at frame {worst_frame} "
          f"(sink {rest_low - low:.4f} m, limit {PENETRATION:.4f})")
    ok = (rest_low - low) <= PENETRATION

    # A take whose feet also *rise* everywhere would pass the sink test vacuously, so pin
    # that the feet do reach the floor at all: some frame has to come back to the rest
    # height. This is the half that failed for a whole round — the take floated, so the
    # sink test was satisfied by a character that never touched the ground.
    lowest_per_frame = per_frame.min(axis=1)
    touching = bool((lowest_per_frame <= rest_low + PENETRATION).any())
    print(f"  some frame puts a foot back on the floor: {'OK' if touching else 'FAIL'}")
    ok &= touching

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
