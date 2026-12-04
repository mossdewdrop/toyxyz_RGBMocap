"""Gate the foot lock of a retargeted character.

`retarget_rig --foot-lock` runs the reference's contact solve on the character's own
legs after the rotation transfer: the correction's stances as timing, the character's
skinned soles as geometry. This is the acceptance B3d asked the next attempt to be
judged by — the sole material's speed while the source's foot is planted — and the
structural promises the solve makes: only the hips' position and the four leg bones
move, a frame in front of the motion stays as it was, and a take with nothing to lock
is the plain transfer, byte for byte.

The fixture half runs everywhere the retarget gates run (Anna + the recorded 12-frame
take, whose Python-era `corrected_initial_contacts.npz` carries two stances). The real
half measures the two recorded projects under `dist/projects` when they are present,
and says `skipped` for each that is not.

usage: check.cmd check_retarget_footlock_cpp.py
"""
from __future__ import annotations

import os
import importlib.util
import json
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
CONTACTS = ROOT / "projects" / "_native_sam_test" / "person_001" / "corrected_initial_contacts.npz"
SOURCE_FLOOR = -0.013   # the Python-era record's floor for that take
SLIDE_LIMIT_CM = 0.30   # per frame, while planted, after the lock
REAL = ("1mdboyjeqf", "3person_half")


def rig_helpers():
    spec = importlib.util.spec_from_file_location(
        "check_retarget_rig", ROOT / "native_engine" / "tools" / "check_retarget_rig_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(tool, arguments, log):
    with open(log, "w", encoding="utf-8", errors="replace") as stream:
        result = subprocess.run([str(tool), *arguments], stdout=stream, stderr=subprocess.STDOUT,
                                text=True)
    return result.returncode, log.read_text(encoding="utf-8", errors="replace")


def project_floor(project: Path) -> float:
    report = json.loads((project / "corrected_initial_correction.json").read_text(encoding="utf-8"))
    return float(report["floor"])


def project_prefix(project: Path) -> int:
    state = json.loads((project / "project.json").read_text(encoding="utf-8"))
    return 1 if (state.get("export") or {}).get("tpose") else 0


def stances(path: Path):
    with np.load(path) as archive:
        rows = np.asarray(archive["segments"], float).reshape(-1, 6)
    return [(int(row[0]), int(row[1]), int(row[2])) for row in rows]


def main() -> int:
    for path, what in ((TOOL, "retarget_rig"), (IMPORT, "rig_import"), (SCRIPT, "rig_import.py")):
        if not path.is_file():
            print(f"  skipped: {what} is not built")
            return 0
    for path in (TAKE, CONTACTS):
        if not path.is_file():
            print(f"  skipped: no fixture take at {path}")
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
    room = Path(tempfile.mkdtemp(prefix="retarget-footlock-"))
    rig_folder = room / "anna"
    imported = subprocess.run([str(IMPORT), "--source", str(source_fbx), "--out", str(rig_folder),
                               "--script", str(SCRIPT), "--blender", str(blender)],
                              capture_output=True, text=True)
    if imported.returncode != 0:
        print("  import failed: " + (imported.stderr or "").strip()[-300:])
        return 1

    def retarget(source: Path, out: Path, extra=()):
        code, text = run(TOOL, ["--source", str(source), "--rig", str(rig_folder), "--out", str(out),
                                *extra], out.with_suffix(".log"))
        return code, text

    def channels(path: Path):
        joints, frames, frame_time, values = helpers.read_bvh(path)
        at, cursor = {}, 0
        for index, joint in enumerate(joints):
            at[index] = cursor
            cursor += joint["channels"]
        return joints, frames, values, at

    def world_rotations(joints, values, at):
        """World rotation per joint per frame, composed as the file declares. Euler
        channels have two equally valid readings and the writer picks one per frame,
        so two files of one pose are compared here, not by their channel values."""
        out = np.zeros((values.shape[0], len(joints), 3, 3))
        for frame in range(values.shape[0]):
            world = {}
            for index, joint in enumerate(joints):
                if joint.get("end") or joint["channels"] < 3:
                    continue
                first = at[index] + (3 if joint["channels"] == 6 else 0)
                rotation = helpers.compose(joint.get("order") or "ZXY",
                                           np.radians(values[frame, first:first + 3]))
                parent = joint["parent"]
                out[frame, index] = rotation if parent < 0 else world[parent] @ rotation
                world[index] = out[frame, index]
        return out

    ok = True
    print("fixture: Anna <-", TAKE.parent.relative_to(ROOT) if TAKE.is_relative_to(ROOT) else TAKE)

    # --- the lock itself -----------------------------------------------------------
    plain, locked = room / "plain.bvh", room / "locked.bvh"
    code, _ = retarget(TAKE, plain)
    if code != 0:
        print(f"  FAIL: the plain transfer exited {code}")
        return 1
    code, text = retarget(TAKE, locked, ["--foot-lock", "--contacts", str(CONTACTS),
                                         "--source-floor", str(SOURCE_FLOOR)])
    if code != 0:
        print(f"  FAIL: the locked transfer exited {code}: {text.strip()[-300:]}")
        return 1
    record_path = locked.parent / "foot_lock.json"
    if not record_path.is_file():
        print("  FAIL: the locked transfer wrote no foot_lock.json")
        return 1
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not record.get("solved"):
        print(f"  FAIL: the lock did not run: {record.get('reason')}")
        return 1
    segments = stances(CONTACTS)
    print(f"  {record['segments']} stances ({len(segments)} in the record), planted L/R "
          f"{record['planted_left']}/{record['planted_right']} frames, floor {record['floor']:.3f} m")
    ok &= record["segments"] == len(segments) and record["planted_left"] > 0 and record["planted_right"] > 0

    for side, key in (("L", "slide_before_cm"), ("R", "slide_before_right_cm")):
        after = record["slide_after_cm" if side == "L" else "slide_after_right_cm"]
        before = record[key]
        verdict = "OK" if after <= SLIDE_LIMIT_CM else "FAIL"
        print(f"  slide while planted, {side}: {before:.2f} -> {after:.2f} cm/frame (limit "
              f"{SLIDE_LIMIT_CM:.2f}) -> {verdict}")
        ok &= after <= SLIDE_LIMIT_CM
    # A lock that snaps shows up as a foot that jumps between two frames, planted or not.
    step_before, step_after = record["worst_step_before_cm"], record["worst_step_after_cm"]
    step_limit = 1.5 * step_before + 0.5
    verdict = "OK" if step_after <= step_limit else "FAIL"
    print(f"  worst ankle step, any frame: {step_before:.2f} -> {step_after:.2f} cm (limit "
          f"{step_limit:.2f}) -> {verdict}")
    ok &= step_after <= step_limit
    unreachable = record["unreachable_left"] + record["unreachable_right"]
    planted = record["planted_left"] + record["planted_right"]
    verdict = "OK" if unreachable <= max(3, 0.1 * planted) else "FAIL"
    print(f"  unreachable planted frames: {unreachable} of {planted}; hips moved up to "
          f"{record['root_shift_max_cm']:.1f} cm -> {verdict}")
    ok &= unreachable <= max(3, 0.1 * planted)
    print(f"  planted thigh/shin {record['planted_direction_deg']:.1f} deg off the source "
          f"(a shorter or longer leg must bend differently; reported, not asserted)")

    # --- what the lock is allowed to touch ------------------------------------------
    joints, frames, values, at = channels(plain)
    joints_locked, frames_locked, values_locked, at_locked = channels(locked)
    if len(joints) != len(joints_locked) or frames != frames_locked:
        print("  FAIL: the locked take changed the skeleton or the frame count")
        return 1
    rest = np.zeros((len(joints), 3))
    for index, joint in enumerate(joints):
        parent = joint["parent"]
        rest[index] = np.array(joint["offset"], float) + (rest[parent] if parent >= 0 else 0.0)
    root = next(index for index, joint in enumerate(joints) if joint["parent"] < 0)
    rotations = world_rotations(joints, values, at)
    rotations_locked = world_rotations(joints_locked, values_locked, at_locked)
    real = [index for index, joint in enumerate(joints) if not joint.get("end") and joint["channels"] >= 3]

    def worst_turn(index):
        difference = rotations_locked[:, index] @ np.swapaxes(rotations[:, index], -1, -2)
        cosine = (np.trace(difference, axis1=1, axis2=2) - 1.0) / 2.0
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max())

    turned = [(joints[index]["name"], float(rest[index][1]), worst_turn(index))
              for index in real if index != root and worst_turn(index) > 0.01]
    turned_set = {index for index in real if index != root and worst_turn(index) > 0.01}

    def has_turned_ancestor(index):
        parent = joints[index]["parent"]
        while parent >= 0:
            if parent in turned_set:
                return True
            parent = joints[parent]["parent"]
        return False

    # Two bones are the roots of every change — the thighs, a left/right pair in the lower
    # half of the body — with the knees and Anna's leg helpers under them. The ankles, the
    # lowest bones at rest, keep the frames the transfer gave. (The file's root may sit at
    # the floor on some rigs, so "lower half" is measured against the skeleton, not it.)
    roots_of_change = [index for index in turned_set if not has_turned_ancestor(index)]
    ankles = sorted((index for index in real if index != root), key=lambda index: rest[index][1])[:2]
    ankles_kept = all(worst_turn(index) <= 0.01 for index in ankles)
    middle = float(np.median(rest[real][:, 1]))
    below = all(rest[index][1] < middle for index in roots_of_change)
    thighs = len(roots_of_change) == 2 and abs(rest[roots_of_change[0]][1] - rest[roots_of_change[1]][1]) < 0.02
    verdict = "OK" if thighs and below and ankles_kept else "FAIL"
    print(f"  bones whose world rotation changed: {len(turned)}, all under the two thighs "
          f"({', '.join(joints[index]['name'] + '@' + format(rest[index][1], '.2f') for index in roots_of_change)}); "
          f"ankles keep theirs: {'yes' if ankles_kept else 'NO'} -> {verdict}")
    ok &= thighs and below and ankles_kept

    # --- nothing to lock is the plain transfer ---------------------------------------
    degraded = room / "degraded.bvh"
    code, text = retarget(TAKE, degraded, ["--foot-lock"])
    same = degraded.is_file() and degraded.read_bytes() == plain.read_bytes()
    verdict = "OK" if code == 0 and same else "FAIL"
    print(f"  --foot-lock without --contacts: exit {code}, take identical to the plain transfer -> {verdict}")
    ok &= code == 0 and same
    code, text = retarget(TAKE, room / "inplace.bvh",
                          ["--foot-lock", "--contacts", str(CONTACTS), "--root-motion", "in-place"])
    verdict = "OK" if code == 2 else "FAIL"
    print(f"  --foot-lock with --root-motion in-place: exit {code} (refused) -> {verdict}")
    ok &= code == 2

    # --- the recorded projects, when this tree has them ----------------------------
    for name in REAL:
        project = ROOT / "dist" / "projects" / name
        motion = project / "motion.bvh"
        contacts = project / "corrected_initial.npz"
        if not (motion.is_file() and contacts.is_file()):
            print(f"{name}: skipped: not under dist/projects")
            continue
        out = room / f"{name}.bvh"
        extra = ["--foot-lock", "--contacts", str(contacts), "--source-floor",
                 str(project_floor(project)), "--prefix-frames", str(project_prefix(project))]
        code, text = retarget(motion, out, extra)
        if code != 0 or not (room / "foot_lock.json").is_file():
            print(f"{name}: FAIL: exit {code}: {text.strip()[-300:]}")
            ok = False
            continue
        record = json.loads((room / "foot_lock.json").read_text(encoding="utf-8"))
        if not record.get("solved"):
            print(f"{name}: FAIL: {record.get('reason')}")
            ok = False
            continue
        line_ok = True
        for side, before, after in (("L", record["slide_before_cm"], record["slide_after_cm"]),
                                    ("R", record["slide_before_right_cm"], record["slide_after_right_cm"])):
            limit = max(SLIDE_LIMIT_CM, 0.2 * before)
            verdict = "OK" if after <= limit else "FAIL"
            print(f"{name}: slide while planted, {side}: {before:.2f} -> {after:.2f} cm/frame "
                  f"(limit {limit:.2f}) -> {verdict}")
            line_ok &= after <= limit
        step_limit = 1.5 * record["worst_step_before_cm"] + 0.5
        verdict = "OK" if record["worst_step_after_cm"] <= step_limit else "FAIL"
        print(f"{name}: worst ankle step: {record['worst_step_before_cm']:.2f} -> "
              f"{record['worst_step_after_cm']:.2f} cm (limit {step_limit:.2f}) -> {verdict}")
        line_ok &= record["worst_step_after_cm"] <= step_limit
        unreachable = record["unreachable_left"] + record["unreachable_right"]
        planted = record["planted_left"] + record["planted_right"]
        verdict = "OK" if unreachable <= 0.1 * planted and record["root_shift_max_cm"] <= 25.0 else "FAIL"
        print(f"{name}: {record['segments']} stances, planted {planted} frames, unreachable {unreachable}, "
              f"hips moved up to {record['root_shift_max_cm']:.1f} cm, pins within "
              f"{record['contact_error_max_mm']:.1f} mm, {record['seconds']:.2f} s -> {verdict}")
        line_ok &= unreachable <= 0.1 * planted and record["root_shift_max_cm"] <= 25.0
        # The prefix frame (a T-pose on one of them) is left exactly as the transfer wrote it.
        prefix = project_prefix(project)
        if prefix:
            plain_out = room / f"{name}.plain.bvh"
            retarget(motion, plain_out)
            plain_joints, _, plain_values, plain_at = channels(plain_out)
            locked_joints, _, locked_values, locked_at = channels(out)
            before = world_rotations(plain_joints, plain_values[:prefix], plain_at)
            after = world_rotations(locked_joints, locked_values[:prefix], locked_at)
            same = bool(np.allclose(before, after, atol=1e-6) and
                        np.allclose(plain_values[:prefix, :3], locked_values[:prefix, :3], atol=1e-6))
            print(f"{name}: the {prefix} frame(s) in front of the motion are untouched -> "
                  f"{'OK' if same else 'FAIL'}")
            line_ok &= same
        ok &= line_ok

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
