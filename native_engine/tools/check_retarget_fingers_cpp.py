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

import os
import importlib.util
import json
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
INFER = RELEASE / "rig_infer.exe"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
TAKE = ROOT / "projects" / "_native_sam_test" / "person_001" / "motion.bvh"
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
# Degrees between consecutive segments, so no frame convention and no scale enters. Measured
# 2026-11-29 on the recorded take, pairing each character segment with the source segment its two
# ends actually took: the distal knuckle reads 21.3 deg without the hand alignment and 0.0 with
# it, so 25 and 2 are those measurements with headroom. The proximal knuckle is *not* asserted
# either way — one palm rotation has to serve five fingers, and it stays far from exact.
DISTAL_LIMIT = 25.0
ALIGNED_DISTAL_LIMIT = 2.0
# Degrees between a character finger segment and the source segment it took, for a segment whose
# two ends map onto two *adjacent* source joints. With the hand alignment this is exact (0.00
# measured on both hands), so the limit is that with room for another rig's binding pattern.
DIRECT_LIMIT = 0.5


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


def bend(first, middle, last):
    """The angle at `middle`, per frame, in degrees."""
    u = middle - first
    v = last - middle
    cosine = (u * v).sum(axis=-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def knuckle_gaps(character, joints, source, source_joints, fingers, reported, body):
    """Worst proximal and distal gap, each char segment against the one it took.

    The character's chains are partial on most rigs — Anna maps 20 of its 30 phalanx slots — so
    the char bone at position i is not the source's phalanx i. The tool reports which source
    joint each bone took, and a char segment is compared against the source segment between the
    two joints its own two ends stand for. Pairing by position instead compared the wrong
    segments and read 10.1 deg on a take whose real gap is 21.3.
    """
    ci = {joint["name"]: index for index, joint in enumerate(joints)}
    si = {joint["name"]: index for index, joint in enumerate(source_joints)}
    proximal = 0.0
    distal = 0.0
    for side in ("Left", "Right"):
        wrist = body.get(f"{side}Hand")
        if wrist not in ci or f"{side}Hand" not in si:
            continue
        for finger in FINGERS:
            bones = [fingers.get(f"{side}Hand{finger}{p}") for p in (1, 2, 3)]
            chain = [(bone, reported[bone]) for bone in bones if bone and bone in reported]
            if len(chain) < 2:
                continue
            char_points = [ci[wrist]] + [ci[bone] for bone, _ in chain]
            src_points = [si[f"{side}Hand"]] + [si[slot] for _, slot in chain]
            for joint in range(len(chain) - 1):
                want = bend(source[:, src_points[joint]], source[:, src_points[joint + 1]],
                            source[:, src_points[joint + 2]])
                got = bend(character[:, char_points[joint]], character[:, char_points[joint + 1]],
                           character[:, char_points[joint + 2]])
                gap = float(np.abs(want - got).max())
                if joint == 0:
                    proximal = max(proximal, gap)
                else:
                    distal = max(distal, gap)
    return proximal, distal


def direction_gaps(character, joints, source, source_joints, fingers, reported, body):
    """Worst angle between each intra-finger segment and the source segment it took.

    A *direction* is what the transfer claims to reproduce; a fingertip *position* is not, and
    the decomposition measured 2026-11-29 shows why: with the hand alignment the directions are
    exact while the tips still miss by up to 5.5 cm inside complete three-bone chains, because
    the two rigs' phalanx lengths differ and a partial chain redistributes an arc. So direction
    is gated and position is not. The wrist-to-first-phalanx segment is excluded — one palm
    rotation serves five fingers — and is reported separately.
    """
    ci = {joint["name"]: index for index, joint in enumerate(joints)}
    si = {joint["name"]: index for index, joint in enumerate(source_joints)}
    parent_of = {index: joint["parent"] for index, joint in enumerate(joints)}
    # The source's own hierarchy, so a segment between two *adjacent* source joints can be told
    # from one that spans an arc: a character bone with no phalanx of its own has to carry the
    # whole arc of the source's two, and its direction then follows the source's bend.
    src_parent = {}
    for index, joint in enumerate(source_joints):
        src_parent[joint["name"]] = (source_joints[joint["parent"]]["name"]
                                     if joint["parent"] >= 0 else None)
    direct = 0.0
    arc = 0.0
    palm = 0.0
    measured = 0
    for side in ("Left", "Right"):
        wrist = body.get(f"{side}Hand")
        if wrist not in ci or f"{side}Hand" not in si:
            continue
        for finger in FINGERS:
            bones = [fingers.get(f"{side}Hand{finger}{p}") for p in (1, 2, 3)]
            chain = [(bone, reported[bone]) for bone in bones if bone and bone in reported]
            if not chain:
                continue
            char_points = [ci[wrist]] + [ci[bone] for bone, _ in chain]
            src_points = [si[f"{side}Hand"]] + [si[slot] for _, slot in chain]
            for joint in range(len(chain)):
                # Only a segment between two bones that are adjacent in the character's own
                # hierarchy is one the transfer drives: a chain that skips a phalanx the rig
                # still has leaves an undriven bone in the middle, and the span across it is not
                # a direction any rotation was asked to reproduce.
                if parent_of.get(char_points[joint + 1]) != char_points[joint]:
                    continue
                measured += 1
                char_step = character[:, char_points[joint + 1]] - character[:, char_points[joint]]
                src_step = source[:, src_points[joint + 1]] - source[:, src_points[joint]]
                one_to_one = src_parent.get(chain[joint][1]) == (
                    reported.get(joints[char_points[joint]]["name"])
                    if joint > 0 else None)
                char_unit = char_step / np.maximum(
                    np.linalg.norm(char_step, axis=1, keepdims=True), 1e-12)
                src_unit = src_step / np.maximum(
                    np.linalg.norm(src_step, axis=1, keepdims=True), 1e-12)
                cosine = (char_unit * src_unit).sum(axis=-1)
                worst = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max())
                if joint == 0:
                    palm = max(palm, worst)
                elif one_to_one:
                    direct = max(direct, worst)
                else:
                    arc = max(arc, worst)
    return palm, direct, arc, measured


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
            print(f"  retarget failed (exit {result.returncode}): " +
                  ((result.stderr or result.stdout or "").strip()[-400:] or "no output"))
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

        # The assertions above are the binding — the rule. This is the outcome a rigger sees: the
        # angle between consecutive segments, which is the part of B3's "the fingers do the same
        # gesture" that two different binds can be compared on at all.
        spec = importlib.util.spec_from_file_location(
            "check_retarget_rig", ROOT / "native_engine" / "tools" / "check_retarget_rig_cpp.py")
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        joints, _, _, values = helpers.read_bvh(room / "motion.bvh")
        source_joints, _, _, source_values = helpers.read_bvh(TAKE)
        character = helpers.forward(joints, values)
        source = helpers.forward(source_joints, source_values)
        body = mapped["body"]

        # The same take with the hand rest alignment, which is the option the panel offers.
        aligned_out = room / "motion_aligned.bvh"
        aligned_run = subprocess.run([str(TOOL), "--source", str(TAKE), "--rig", str(rig_folder),
                                      "--map", str(rig_folder / "map.json"),
                                      "--out", str(aligned_out), "--align-hands"],
                                     capture_output=True, text=True)
        aligned = None
        if aligned_run.returncode == 0:
            aligned_joints, _, _, aligned_values = helpers.read_bvh(aligned_out)
            aligned = helpers.forward(aligned_joints, aligned_values)

        proximal, distal = knuckle_gaps(character, joints, source, source_joints, fingers,
                                        reported, body)
        within = distal <= DISTAL_LIMIT
        ok &= within
        print(f"  distal knuckle bends, source vs character: worst {distal:.1f} deg "
              f"(limit {DISTAL_LIMIT:g}) -> {'OK' if within else 'FAIL'}")
        if aligned is None:
            print("  --align-hands did not run -> FAIL")
            ok = False
        else:
            aligned_proximal, aligned_distal = knuckle_gaps(
                aligned, aligned_joints, source, source_joints, fingers, reported, body)
            straight = aligned_distal <= ALIGNED_DISTAL_LIMIT
            ok &= straight
            print(f"  with --align-hands: distal {aligned_distal:.1f} deg "
                  f"(limit {ALIGNED_DISTAL_LIMIT:g}), proximal {aligned_proximal:.1f} deg -> "
                  f"{'OK' if straight else 'FAIL'}")
            # The claim the transfer actually makes: every intra-finger segment points where
            # the source's does. Positions cannot follow, because the phalanx lengths differ.
            palm_gap, direct_gap, arc_gap, measured = direction_gaps(
                aligned, aligned_joints, source, source_joints, fingers, reported, body)
            # Measured, not gated, and the number is a finding rather than a target: the bends
            # down a finger are exact (0.0 deg above) while the segments' absolute directions
            # are up to this far from the source's, which is what a chain rigidly rotated about
            # its root looks like. The derivation says alignment should make each segment exact
            # when both of its ends are mapped; the measurement disagrees and nothing here has
            # resolved why, so it is recorded instead of asserted (handover open item 1).
            # Two kinds of segment, and only one of them can be exact. A character bone whose
            # mapped source joint is the source's own parent takes one segment and reproduces it
            # (0.00 measured); a bone carrying a whole arc has no single source direction to
            # match, and its error is the source's bend — which the arc distribution is supposed
            # to absorb, not remove.
            pointing = direct_gap <= DIRECT_LIMIT
            ok &= pointing
            print(f"  {measured} driven intra-finger segments: one-to-one ones within "
                  f"{direct_gap:.2f} deg of the source's (limit {DIRECT_LIMIT:g}) -> "
                  f"{'OK' if pointing else 'FAIL'}")
            print(f"  the segments that carry a source arc: {arc_gap:.1f} deg — NOT gated, it is "
                  f"the source's own bend across the arc")
            print(f"  the wrist-to-first-phalanx segment: {palm_gap:.1f} deg — NOT gated, one "
                  f"palm rotation serves five fingers (handover open item 1)")
        print(f"  proximal knuckle, finger root against the hand: worst {proximal:.1f} deg — "
              f"NOT gated, known not reproduced (handover open item 1)")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
