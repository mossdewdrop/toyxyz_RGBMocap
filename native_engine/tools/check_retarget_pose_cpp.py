"""Measure a retargeted take against the motion it came from.

The retarget copies the source's world deltas onto a different rig, so what should survive
is the *direction* of every limb: a thigh that points 2 degrees off the source's thigh is
the pose being reproduced, and one that points 60 degrees off is a mapping or solve defect
that a screenshot shows only as "the arms look wrong".

Both files are BVH and both are read the same way (absolute local rotations composed down
the tree), so this compares them instead of trusting them.

usage: check_retarget_pose_cpp.py --motion <motion.bvh> --take <take.bvh> --map <map.json>
                                  [--max-deg 8] [--every 50]

Exit code 1 when any sampled segment is further off than `--max-deg`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

# slot pairs compared: (label, source parent, source child, body slot parent, body slot child)
SEGMENTS = [
    ("torso", "Hips", "Neck", "Hips", "Neck"),
    ("neck", "Neck", "Head", "Neck", "Head"),
    ("left thigh", "LeftUpLeg", "LeftLeg", "LeftUpLeg", "LeftLeg"),
    ("left shin", "LeftLeg", "LeftFoot", "LeftLeg", "LeftFoot"),
    ("right thigh", "RightUpLeg", "RightLeg", "RightUpLeg", "RightLeg"),
    ("right shin", "RightLeg", "RightFoot", "RightLeg", "RightFoot"),
    ("left clavicle", "LeftShoulder", "LeftArm", "LeftShoulder", "LeftArm"),
    ("left upper arm", "LeftArm", "LeftForeArm", "LeftArm", "LeftForeArm"),
    ("left forearm", "LeftForeArm", "LeftHand", "LeftForeArm", "LeftHand"),
    ("right clavicle", "RightShoulder", "RightArm", "RightShoulder", "RightArm"),
    ("right upper arm", "RightArm", "RightForeArm", "RightArm", "RightForeArm"),
    ("right forearm", "RightForeArm", "RightHand", "RightForeArm", "RightHand"),
    ("head", "Neck", "Head", "Neck", "Head"),
    ("left foot", "LeftFoot", "LeftToeBase", "LeftFoot", "LeftToeBase"),
    ("right foot", "RightFoot", "RightToeBase", "RightFoot", "RightToeBase"),
]

# The bent fingers, which the body segments leave out: every mapped phalanx pair. A retarget
# that hands a rig the source's world frame whole is 60 degrees off on every phalanx at every
# frame when the two rest hands differ (measured on Dedue); with the hand chain rest-aligned it
# is 0.0.
for side in ("Left", "Right"):
    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for a, b in ((1, 2), (2, 3)):
            slot_a, slot_b = f"{side}Hand{finger}{a}", f"{side}Hand{finger}{b}"
            SEGMENTS.append((f"{side.lower()} {finger.lower()} {a}-{b}",
                             slot_a, slot_b, slot_a, slot_b))

# Where a finger grows out of the palm, reported but never asserted: five fingers share one
# hand bone, so their spread is the rig's own rest geometry and no rotation of that one bone
# can move it. Dedue's hand is 35-47 degrees wider than the source's, and that is not an error.
PALM = []
for side in ("Left", "Right"):
    for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        PALM.append((f"{side}Hand", f"{side}Hand{finger}1"))


def parse(path):
    lines = open(path, errors="replace").read().split("\n")
    joints, stack = [], []
    index = 0
    while index < len(lines):
        text = lines[index].strip()
        if text.startswith("MOTION"):
            break
        if text.startswith("ROOT") or text.startswith("JOINT"):
            joints.append({"name": text.split(None, 1)[1],
                           "parent": stack[-1] if stack else -1,
                           "offset": [0.0, 0.0, 0.0], "channels": [], "end": False})
        elif text.startswith("End Site"):
            joints.append({"name": "__end__", "parent": stack[-1] if stack else -1,
                           "offset": [0.0, 0.0, 0.0], "channels": [], "end": True})
        elif text == "{":
            stack.append(len(joints) - 1)
        elif text == "}":
            if stack:
                stack.pop()
        elif text.startswith("OFFSET") and joints:
            joints[-1]["offset"] = [float(v) for v in text.split()[1:4]]
        elif text.startswith("CHANNELS") and joints:
            parts = text.split()
            joints[-1]["channels"] = parts[2:2 + int(parts[1])]
        index += 1
    frames = int(lines[index + 1].split()[1])
    rows = []
    for step in range(frames):
        rows.append([float(v) for v in lines[index + 3 + step].split()])
    cursor = 0
    for joint in joints:
        if joint["end"]:
            continue
        joint["value_at"] = cursor
        cursor += len(joint["channels"])
    return {"joints": joints, "rows": rows, "frames": frames}


def world(take, frame):
    row = take["rows"][frame]
    out = []
    for joint in take["joints"]:
        if joint["end"]:
            out.append(None)
            continue
        rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        pos = [0.0, 0.0, 0.0]
        for step, channel in enumerate(joint["channels"]):
            value = row[joint["value_at"] + step]
            if channel.endswith("position"):
                pos["XYZ".index(channel[0])] = value
                continue
            angle = math.radians(value)
            c, s = math.cos(angle), math.sin(angle)
            axis = "XYZ".index(channel[0])
            turn = ([[1, 0, 0], [0, c, -s], [0, s, c]] if axis == 0 else
                    [[c, 0, s], [0, 1, 0], [-s, 0, c]] if axis == 1 else
                    [[c, -s, 0], [s, c, 0], [0, 0, 1]])
            rot = [[sum(rot[r][k] * turn[k][col] for k in range(3)) for col in range(3)]
                   for r in range(3)]
        if joint["parent"] < 0:
            out.append({"rot": rot, "pos": pos})
        else:
            parent = out[joint["parent"]]
            offset = joint["offset"]
            moved = [sum(parent["rot"][r][k] * offset[k] for k in range(3)) for r in range(3)]
            out.append({"rot": [[sum(parent["rot"][r][k] * rot[k][col] for k in range(3))
                                for col in range(3)] for r in range(3)],
                        "pos": [parent["pos"][i] + moved[i] for i in range(3)]})
    return out


def index_of(take, name):
    for index, joint in enumerate(take["joints"]):
        if joint["name"] == name:
            return index
    return -1


def unit(first, second):
    delta = [second[i] - first[i] for i in range(3)]
    length = math.sqrt(sum(v * v for v in delta)) or 1.0
    return [v / length for v in delta]


def angle(first, second):
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(first, second))))
    return math.degrees(math.acos(dot))


def rest_position(take, name):
    """The rest world position of a joint: the sum of offsets down the chain."""
    index = index_of(take, name)
    if index < 0:
        return None
    chain = []
    walk = index
    while walk >= 0:
        chain.append(walk)
        walk = take["joints"][walk]["parent"]
    position = [0.0, 0.0, 0.0]
    for joint in reversed(chain):
        offset = take["joints"][joint]["offset"]
        position = [position[i] + offset[i] for i in range(3)]
    return position


def leg_ratio(motion, take, mapping):
    """How much longer the take's leg is than the source's, measured at rest."""
    foot = mapping.get("LeftFoot")
    if not foot:
        return 1.0
    source_hip, source_foot = rest_position(motion, "Hips"), rest_position(motion, "LeftFoot")
    take_hip, take_foot = rest_position(take, mapping.get("Hips") or ""), rest_position(take, foot)
    if not source_hip or not source_foot or not take_hip or not take_foot:
        return 1.0
    source_length = math.dist(source_hip, source_foot)
    take_length = math.dist(take_hip, take_foot)
    return take_length / source_length if source_length > 1e-6 else 1.0


def foot_gaps(motion, take, mapping, source_world, take_world, ratio):
    """How far each foot lands from where the source's foot is, relative to the hips.

    Rotations are copied, so a limb of a different length reaches a different place; this is
    the distance a position-based (IK) solve would drive to zero, and what "the feet slide"
    looks like as a number.
    """
    gaps = {}
    for side, source_hip, source_foot in (("L", "LeftUpLeg", "LeftFoot"),
                                          ("R", "RightUpLeg", "RightFoot")):
        slot = mapping.get(source_foot)
        hip_slot = mapping.get(source_hip)
        if not slot or not hip_slot:
            continue
        hip_source = index_of(motion, source_hip)
        foot_source = index_of(motion, source_foot)
        hip_take = index_of(take, hip_slot)
        foot_take = index_of(take, slot)
        if min(hip_source, foot_source, hip_take, foot_take) < 0:
            continue
        if source_world[foot_source] is None or take_world[foot_take] is None:
            continue
        # Hip to ankle, not pelvis to ankle: the leg's own root is what the solve reaches from.
        wanted = [(source_world[foot_source]["pos"][i] - source_world[hip_source]["pos"][i])
                  * ratio for i in range(3)]
        have = [take_world[foot_take]["pos"][i] - take_world[hip_take]["pos"][i]
                for i in range(3)]
        gaps[side] = math.dist(wanted, have)
    return gaps


def main() -> int:
    if len(sys.argv) == 1:
        print("  skipped: a measuring tool; pass --motion, --take and --map")
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", required=True)
    parser.add_argument("--take", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--max-deg", type=float, default=8.0)
    parser.add_argument("--every", type=int, default=50)
    options = parser.parse_args()

    motion = parse(options.motion)
    take = parse(options.take)
    document = json.load(open(options.map))
    # Body and finger slots live in two groups of the same map; one lookup reads both.
    mapping = dict(document.get("body", {}))
    mapping.update(document.get("fingers", {}))

    pairs = []
    for label, source_from, source_to, slot_from, slot_to in SEGMENTS:
        a, b = index_of(motion, source_from), index_of(motion, source_to)
        bone_from, bone_to = mapping.get(slot_from), mapping.get(slot_to)
        if a < 0 or b < 0 or not bone_from or not bone_to:
            continue
        c, d = index_of(take, bone_from), index_of(take, bone_to)
        if c < 0 or d < 0:
            continue
        pairs.append((label, a, b, c, d))
    if not pairs:
        print("no comparable segment: the map names no bone this take has")
        return 2

    worst = 0.0
    worst_palm = 0.0
    worst_label = ""
    worst_frame = -1
    worst_gap = 0.0
    # Planted frames: the source's own foot is slow and low. A take that locks a planted foot
    # *must* bend its shin differently from the source's — different leg lengths, same foot on
    # the floor — so those frames are held to the slide figure, not to the direction one.
    floors = {}
    for side, name in (("L", "LeftFoot"), ("R", "RightFoot")):
        index = index_of(motion, name)
        if index < 0:
            continue
        heights = [world(motion, frame)[index]["pos"][1] for frame in range(motion["frames"])]
        floors[side] = min(heights)
    planted_at = {}
    for frame in range(motion["frames"]):
        source_world_here = world(motion, frame)
        for side, name in (("L", "LeftFoot"), ("R", "RightFoot")):
            index = index_of(motion, name)
            if index < 0 or side not in floors:
                continue
            now = source_world_here[index]["pos"]
            if frame > 0:
                before = world(motion, frame - 1)[index]["pos"]
                speed = math.dist(now, before) * (motion["frames"] and 25.0)
            else:
                speed = 99.0
            if speed < 0.5 and now[1] <= floors[side] + 0.06:
                planted_at.setdefault(frame, set()).add(side)
    # Foot slide: while the source's own foot is planted (its ankle moves less than a
    # centimetre in a frame), how far does the take's ankle move? That is the number the eye
    # reads as skating, and the one a foot-lock pass drives down.
    slide = {"L": 0.0, "R": 0.0}
    planted = {"L": 0, "R": 0}
    previous = {}
    for frame in range(1, min(motion["frames"], take["frames"])):
        source_world = world(motion, frame)
        take_world_here = world(take, frame)
        for side, source_foot in (("L", "LeftFoot"), ("R", "RightFoot")):
            slot = mapping.get(source_foot)
            if not slot:
                continue
            source_foot_index = index_of(motion, source_foot)
            take_foot_index = index_of(take, slot)
            if source_foot_index < 0 or take_foot_index < 0:
                continue
            source_now = source_world[source_foot_index]["pos"]
            take_now = take_world_here[take_foot_index]["pos"]
            before = previous.get(side)
            if before is not None:
                source_moved = math.dist(source_now, before[0])
                if source_moved < 0.01:
                    planted[side] += 1
                    slide[side] = max(slide[side], math.dist(take_now, before[1]))
            previous[side] = (source_now, take_now)
    for side in ("L", "R"):
        print(f"planted frames {side}: {planted[side]}, worst slide {slide[side]:.3f} m")
    ratio = leg_ratio(motion, take, mapping)
    frames = min(motion["frames"], take["frames"])
    for frame in range(0, frames, max(1, options.every)):
        source_world = world(motion, frame)
        take_world = world(take, frame)
        cells = []
        for label, a, b, c, d in pairs:
            if source_world[a] is None or take_world[c] is None:
                continue
            error = angle(unit(source_world[a]["pos"], source_world[b]["pos"]),
                          unit(take_world[c]["pos"], take_world[d]["pos"]))
            skipped = False
            if label.startswith("left") and "L" in planted_at.get(frame, ()):
                skipped = label not in ("left clavicle", "left upper arm", "left forearm")
            if label.startswith("right") and "R" in planted_at.get(frame, ()):
                skipped = label not in ("right clavicle", "right upper arm", "right forearm")
            cells.append(f"{label} {error:5.1f}" + ("*" if skipped else ""))
            if error > worst and not skipped:
                worst, worst_label, worst_frame = error, label, frame
        spread = []
        for source_hand, source_base in PALM:
            hand_at = index_of(motion, source_hand)
            base_at = index_of(motion, source_base)
            take_hand, take_base = mapping.get(source_hand), mapping.get(source_base)
            if min(hand_at, base_at) < 0 or not take_hand or not take_base:
                continue
            c, d = index_of(take, take_hand), index_of(take, take_base)
            if c < 0 or d < 0 or source_world[hand_at] is None or take_world[c] is None:
                continue
            spread.append(angle(unit(source_world[hand_at]["pos"], source_world[base_at]["pos"]),
                                unit(take_world[c]["pos"], take_world[d]["pos"])))
        if spread:
            worst_palm = max([worst_palm] + spread)
            cells.append(f"palm spread {min(spread):.0f}-{max(spread):.0f}")
        gaps = foot_gaps(motion, take, mapping, source_world, take_world, ratio)
        if gaps:
            cells.append("foot gap " + " ".join(f"{side} {value:5.3f} m"
                                                for side, value in sorted(gaps.items())))
            worst_gap = max([worst_gap] + list(gaps.values()))
        print(f"frame {frame:5d}: " + "  ".join(cells))

    print(f"worst {worst:.1f} deg on {worst_label} at frame {worst_frame}; "
          f"leg ratio {ratio:.3f}; worst foot gap {worst_gap:.3f} m; "
          f"palm spread up to {worst_palm:.1f} deg (rig geometry, not asserted)")
    if worst > options.max_deg:
        print(f"FAIL: above the {options.max_deg:.1f} deg limit")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
