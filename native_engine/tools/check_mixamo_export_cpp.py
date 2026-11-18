"""Diff the C++ BVH export against `mocap/mixamo_rig.write_bvh`, line by line.

Both sides get the same rig, root path and local rotations; the files are then
compared as text. Line endings are normalised because the reference opens the
file in text mode on Windows (CRLF) while the C++ writer emits LF.

usage: runtime/python.exe native_engine/tools/check_mixamo_export_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mocap import bvh_bind, mixamo_rig  # noqa: E402
from mocap.source_animation import source_rig  # noqa: E402
from check_mixamo_retarget_cpp import root_sequence, world_sequence  # noqa: E402
from check_mixamo_skeleton_cpp import anatomy_joints, human_rest  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
FPS = 30.0


def build_rig(rest: np.ndarray) -> dict:
    anatomy = anatomy_joints(np.random.default_rng(3), rest, 55)
    return source_rig(mixamo_rig.skeleton(rest, anatomy, source_anchors=True), rest)


def read_lines(path: Path) -> list:
    with open(path, "r", encoding="ascii", newline="") as stream:
        return stream.read().replace("\r\n", "\n").splitlines()


def tokens(line: str) -> list:
    """Sign-normalised tokens: a vanishing value may print with either zero sign."""
    out = []
    for token in line.split():
        try:
            out.append("0" if float(token) == 0.0 else token)
        except ValueError:
            out.append(token)
    return out


def compare(name: str, got: Path, expected: Path) -> bool:
    left, right = read_lines(got), read_lines(expected)
    if len(left) != len(right):
        print(f"  {name}: FAIL - {len(left)} vs {len(right)} lines")
        return False
    differences = []
    zero_sign = 0
    for index, (a, b) in enumerate(zip(left, right)):
        if a == b:
            continue
        first, second = tokens(a), tokens(b)
        if first == second:
            # Only a vanishing value's sign differs, which no importer can see.
            zero_sign += 1
            continue
        wrong = [column for column, (x, y) in enumerate(zip(first, second)) if x != y]
        differences.append((index + 1, wrong[:6], a, b))
    if not differences:
        print(f"  {name}: {len(left)} lines identical"
              + (f" ({zero_sign} differ only in a zero's sign)" if zero_sign else ""))
        return True
    print(f"  {name}: FAIL - {len(differences)} of {len(left)} lines differ")
    for number, columns, a, b in differences[:4]:
        print(f"    line {number}, values {columns}")
        print(f"      cpp  {a[:160]}")
        print(f"      py   {b[:160]}")
    return False


def parse_bvh(path: Path):
    """Joint names, offsets, channel orders, parents and per-frame matrices."""
    from scipy.spatial.transform import Rotation

    lines = read_lines(path)
    names, offsets, ends, orders, widths, parents = [], [], [], [], [], []
    stack = []
    pending = -1
    end_site = False
    in_end_site = False
    motion = None
    for index, line in enumerate(lines):
        text = line.strip()
        if text.startswith("JOINT ") or text.startswith("ROOT "):
            names.append(text.split(" ", 1)[1])
            parents.append(stack[-1] if stack else -1)
            pending = len(names) - 1
            end_site = False
        elif text == "{":
            if end_site:
                # The End Site block belongs to the open joint: it neither pushes
                # nor pops the joint stack.
                end_site = False
                in_end_site = True
            elif pending >= 0:
                stack.append(pending)
                pending = -1
        elif text == "End Site":
            end_site = True
        elif text == "}":
            if in_end_site:
                in_end_site = False
            elif stack:
                stack.pop()
        elif text.startswith("OFFSET"):
            values = [float(value) for value in text.split()[1:4]]
            if in_end_site:
                ends.append(values)
            else:
                offsets.append(values)
        elif text.startswith("CHANNELS"):
            parts = text.split()[2:]
            orders.append([part[:-8] for part in parts if part.endswith("rotation")])
            widths.append(len(parts))
        elif text == "MOTION":
            frames = int(lines[index + 1].split(":", 1)[1])
            rows = [[float(value) for value in lines[index + 3 + row].split()]
                    for row in range(frames)]
            motion = (frames, rows)
            break
    frames, rows = motion
    while len(ends) < len(names):
        ends.append([0.0, 0.0, 0.0])
    matrices = []
    for row in rows:
        start = 0
        per_frame = []
        for order, width in zip(orders, widths):
            # The root carries three position channels before its rotations.
            values = row[start + width - 3:start + width]
            start += width
            per_frame.append(Rotation.from_euler("".join(letter.upper() for letter in order),
                                                 np.radians(values)).as_matrix())
        matrices.append(np.stack(per_frame))
    return names, offsets[:len(names)], ends, orders, np.stack(matrices), parents, rows


def world_positions(parsed) -> np.ndarray:
    """Joint positions the file plays, frames x joints x 3, and world rotations."""
    names, offsets, _ends, _orders, matrices, parents, rows = parsed
    frames = matrices.shape[0]
    world = np.empty_like(matrices)
    world[:, 0] = matrices[:, 0]
    for joint in range(1, len(names)):
        world[:, joint] = world[:, parents[joint]] @ matrices[:, joint]
    positions = np.zeros((frames, len(names), 3))
    positions[:, 0] = np.asarray(rows)[:, :3]
    for joint in range(1, len(names)):
        parent = parents[joint]
        positions[:, joint] = (positions[:, parent] +
                               np.einsum("tij,j->ti", world[:, parent],
                                         np.asarray(offsets[joint], dtype=float)))
    return positions, world


def compare_equivalent(name: str, got: Path, expected: Path) -> bool:
    """Per-joint Euler orders may tie; compare the poses they encode instead."""
    left = parse_bvh(got)
    right = parse_bvh(expected)
    ok = True
    if left[0] != right[0]:
        print(f"  {name}: FAIL - joint names differ")
        ok = False
    if not np.allclose(left[1], right[1], atol=0, rtol=0):
        print(f"  {name}: FAIL - hierarchy offsets differ")
        ok = False
    if not np.allclose(left[2], right[2], atol=0, rtol=0):
        print(f"  {name}: FAIL - leaf offsets differ")
        ok = False
    different = sum(1 for a, b in zip(left[3], right[3]) if a != b)
    error = float(np.abs(left[4] - right[4]).max())
    print(f"  {name}: {len(left[0])} joints, {left[4].shape[0]} frames, "
          f"{different} joint(s) chose another equally valid order, "
          f"pose max|diff|={error:.3e} -> {'OK' if ok and error <= 1e-9 else 'FAIL'}")
    return ok and error <= 1e-9


def well_formed(path: Path, frames: int) -> bool:
    """Every frame row must carry exactly the channels the hierarchy declares."""
    lines = read_lines(path)
    channels = sum(int(line.split()[1]) for line in lines
                   if line.strip().startswith("CHANNELS"))
    start = next(index for index, line in enumerate(lines) if line == "MOTION")
    rows = lines[start + 3:start + 3 + frames]
    widths = {len(row.split()) for row in rows}
    ok = len(rows) == frames and widths == {channels}
    print(f"  structure: {channels} declared channels, rows hold {sorted(widths)}"
          f" -> {'OK' if ok else 'FAIL'}")
    return ok


def run(name: str, rig: dict, root: np.ndarray, local: np.ndarray,
        writer: str = "classic") -> bool:
    frames = len(root)
    work = Path(tempfile.mkdtemp(prefix="mixamo_export_"))
    np.savez(work / "in.npz", rest=np.asarray(rig["rest"], np.float64),
             parents=np.asarray(rig["parents"], np.int64),
             ends=np.asarray(rig["ends"], np.float64),
             alignment=np.asarray(rig["alignment"], np.float64).reshape(22, 9),
             local=np.asarray(local, np.float64).reshape(frames, 52, 9), root=root,
             fps=np.array([FPS]))
    mode = "--export-bvh" if writer == "classic" else "--export-bvh-source"
    result = subprocess.run([str(EXE), mode, "--input", str(work / "in.npz"),
                             "--out", str(work / "cpp.bvh")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe failed: {result.stderr}")
    print("  " + result.stdout.strip())
    if writer == "classic":
        mixamo_rig.write_bvh(work / "python.bvh", rig, root, local, FPS)
    else:
        from mocap.source_bvh import write_bvh as source_write_bvh

        source_write_bvh(work / "python.bvh", rig, root, local, FPS)
    if writer == "classic":
        identical = compare(name, work / "cpp.bvh", work / "python.bvh")
    else:
        identical = compare_equivalent(name, work / "cpp.bvh", work / "python.bvh")
    shaped = well_formed(work / "cpp.bvh", frames)
    return identical and shaped


def main() -> int:
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(23)
    rest = human_rest(rng)
    rig = build_rig(rest)
    frames = 10
    world = world_sequence(rng, frames, smooth=True)
    root = root_sequence(rng, frames)
    local = mixamo_rig.from_source(rig, root, world, constrain=True)[0]
    ok = [run("retargeted motion", rig, root, local)]

    # A synthetic take: one joint in the gimbal band, one hinge past half a turn
    # and one elbow, everything else free.
    basis = bvh_bind.bind_pose(rig)["basis"]
    parents = rig["parents"]
    synthetic = Rotation.random(4 * 52, random_state=31).as_matrix().reshape(4, 52, 3, 3)

    def set_converted(joint: int, matrix: np.ndarray) -> None:
        synthetic[:, joint] = basis[parents[joint]] @ matrix @ basis[joint].T

    set_converted(6, Rotation.from_euler("ZXY", [0.3, np.pi / 2, 0.0]).as_matrix())
    set_converted(4, Rotation.from_rotvec(np.radians(200.0) * np.array([1.0, 0.0, 0.0]))
                  .as_matrix())
    set_converted(18, Rotation.from_rotvec(np.radians(40.0) * np.array([0.0, 1.0, 0.0]))
                  .as_matrix())
    ok.append(run("gimbal, long hinge, elbow", rig, root_sequence(rng, 4), synthetic))
    ok.append(run("gimbal, long hinge, elbow, per-joint orders", rig, root_sequence(rng, 4),
                  synthetic, writer="source"))

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
