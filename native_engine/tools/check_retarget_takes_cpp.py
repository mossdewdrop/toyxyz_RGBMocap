"""Retarget every recorded take, not only the certified one.

`check_retarget_rig_cpp.py` and `check_retarget_face_cpp.py` both drive `motion.bvh`, the take the
round certified. The recorded project holds five BVH files but only **two distinct motions** —
`motion.bvh` is byte-identical in its MOTION section to `corrected_initial_motion.bvh` and
`corrected_initial_flow-*.bvh`, and the two `initial_*` files are the pre-correction pass — so this
sweeps the distinct ones, which is where the joint values actually differ.

That matters because the face path crashed once in forty runs *on one take* (handover:
`retarget_rig --face`, an access violation from a child list that was never grown). A gate that
only ever sees one take cannot tell a data-dependent fault from a lucky sample; this one runs the
character retarget on each take, twice, with the face take attached, and asserts every run exits
0, appends the twenty expression bones, and writes finite positions.

usage: check.cmd check_retarget_takes_cpp.py
"""
from __future__ import annotations

import os
import hashlib
import importlib.util
import json
import shutil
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
TAKES = ROOT / "projects" / "_native_sam_test" / "person_001"
ATTEMPTS = 2
# A neutral adult interocular distance. Only the ratio between it and the head matters here: it
# scales where the expression bones hang, and every assertion below is scale-free.
INTEROCULAR = 0.063


def rig_helpers():
    spec = importlib.util.spec_from_file_location(
        "check_retarget_rig", ROOT / "native_engine" / "tools" / "check_retarget_rig_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def face_artifact(path: Path, frames: int) -> None:
    """One blink and one jaw opening, so a rotating and a translating drive are both live."""
    names = ("jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right")
    values = np.zeros((frames, 24), dtype=np.float32)
    values[frames // 2, names.index("blink_left")] = 1.0
    values[frames // 2, names.index("jaw_open")] = 1.0
    np.savez(path, values=values, valid=np.ones(frames, dtype=np.uint8),
             fps=np.array([30.0]))


def distinct_takes() -> list[Path]:
    """One representative per distinct motion, because three of the five files are copies."""
    seen: dict[str, Path] = {}
    for path in sorted(TAKES.glob("*.bvh")):
        data = path.read_bytes()
        motion = data[data.index(b"MOTION"):] if b"MOTION" in data else data
        digest = hashlib.sha256(motion).hexdigest()
        seen.setdefault(digest, path)
    return sorted(seen.values())


def main() -> int:
    for path, what in ((TOOL, "retarget_rig"), (IMPORT, "rig_import"), (INFER, "rig_infer"),
                       (SCRIPT, "rig_import.py")):
        if not path.is_file():
            print(f"  skipped: {what} is not built")
            return 0
    every = sorted(TAKES.glob("*.bvh"))
    takes = distinct_takes()
    if not takes:
        print(f"  skipped: no takes under {TAKES}")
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

    helpers = rig_helpers()
    room = Path(tempfile.mkdtemp(prefix="retarget-takes-"))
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
        bones = len(json.loads(
            (rig_folder / "rig.json").read_text(encoding="utf-8"))["armatures"][0]["bones"])

        print(f"  takes: {len(every)} files, {len(takes)} distinct motions, "
              f"{ATTEMPTS} attempts each")
        for take in takes:
            joints_seen = None
            frames_seen = None
            swing = 0.0
            # Per take, because the frame count comes from the take's own project.
            frames = int(json.loads(
                (take.parent / "project.json").read_text(encoding="utf-8"))["frames"])
            artifact = room / f"{take.stem}-face.npz"
            face_artifact(artifact, frames)
            for attempt in range(ATTEMPTS):
                out = room / f"{take.stem}-{attempt}.bvh"
                result = subprocess.run(
                    [str(TOOL), "--source", str(take), "--rig", str(rig_folder),
                     "--map", str(rig_folder / "map.json"), "--face", str(artifact),
                     "--interocular", str(INTEROCULAR), "--out", str(out),
                     "--out-fbx", str(room / f"{take.stem}-{attempt}.fbx")],
                    capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"  {take.name}: retarget failed (exit {result.returncode}): " +
                          ((result.stderr or result.stdout or "").strip()[-300:] or "no output"))
                    ok = False
                    break
                joints, frames_seen, _, values = helpers.read_bvh(out)
                positions = helpers.forward(joints, values)
                joints_seen = len(joints)
                finite = bool(np.isfinite(positions).all())
                # How far the take moves, not how far it sits from the origin: the recorded
                # actor stands ten metres down the z axis, so an absolute magnitude says
                # nothing about motion.
                swing = max(swing, float(np.ptp(positions, axis=0).max()))
                if not finite:
                    print(f"  {take.name}: non-finite joint positions")
                    ok = False
            if joints_seen is None:
                continue
            counted = joints_seen == bones + 20
            # A character standing still would pass a finiteness test vacuously; 0.1 m of
            # travel is well under any recorded take's swing (the certified one measures
            # 0.778 m) and well over a still rig's rounding.
            moving = swing > 0.1
            ok &= counted and moving
            print(f"  {take.name:34s} {frames_seen} frames, {joints_seen} joints "
                  f"(+20 face), swing {swing:.3f} m -> {'OK' if counted and moving else 'FAIL'}")
    finally:
        shutil.rmtree(room, ignore_errors=True)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
