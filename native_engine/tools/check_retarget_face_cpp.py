"""The expression bones inside an exported take.

`retarget_rig --face <face_params.npz> --interocular <m>` appends the twenty expression
bones under the head, keyed from the face take. This asserts what a character pipeline
depends on, end to end on Anna's rig and the recorded take:

  * 169 joints — the 149 the take drives plus the 20 appended;
  * every face bone named, parented to the same head joint, and placed at the head plus its
    offset in interocular distances (the left and right lids mirrored in X, the jaw below);
  * the FBX carrying the *translations* the BVH cannot: a left blink moves the left lid by
    its drive and leaves the right one exactly alone, while the jaw and the eyes — which
    rotate — have no translation track at all;
  * the same run twice producing the same take.

usage: check.cmd check_retarget_face_cpp.py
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
INFER = RELEASE / "rig_infer.exe"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
TAKE = ROOT / "projects" / "_native_sam_test" / "person_001" / "motion.bvh"
INTEROCULAR = 0.063
BLINK_FRAME = 6

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_retarget_rig_cpp import read_bvh  # noqa: E402


def face_artifact(path: Path, frames: int) -> None:
    """A neutral take with one blink and one jaw opening, so both kinds of drive are live."""
    names = ("jaw_open", "jaw_side", "jaw_forward", "blink_left", "blink_right", "squint_left",
             "squint_right", "brow_up_left", "brow_up_right", "brow_inner_left",
             "brow_inner_right", "mouth_corner_up_left", "mouth_corner_up_right", "mouth_wide",
             "lip_pucker", "lip_roll_upper", "lip_roll_lower", "cheek_up_left", "cheek_up_right",
             "gaze_x", "gaze_y", "head_yaw", "head_pitch", "head_roll")
    values = np.zeros((frames, len(names)), dtype=np.float32)
    values[BLINK_FRAME, names.index("blink_left")] = 1.0
    values[BLINK_FRAME, names.index("jaw_open")] = 1.0
    np.savez(path, values=values, valid=np.ones(frames, dtype=np.uint8),
             fps=np.array([30.0]))


def translations(path: Path) -> dict[str, dict[str, np.ndarray]]:
    spec = importlib.util.spec_from_file_location(
        "fc", ROOT / "native_engine" / "tools" / "check_fbx_export_cpp.py")
    fc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fc)
    version, nodes, raw = fc.load_parser().parse(path)
    objects = [node for node in nodes if node[0] == "Objects"][0]
    models, nodes_by_id, curves = {}, {}, {}
    for name, props, children in objects[2]:
        if name == "Model":
            models[int(props[0])] = props[1].split("\x00")[0]
        elif name == "AnimationCurveNode":
            nodes_by_id[int(props[0])] = props[1].split("\x00")[0]
        elif name == "AnimationCurve":
            keys = None
            for child_name, child_props, _ in children:
                if child_name == "KeyValueFloat":
                    keys = np.asarray(child_props[0], dtype=float)
            curves[int(props[0])] = keys
    connections = [node for node in nodes if node[0] == "Connections"][0]
    bone_of_node, axes = {}, {}
    for name, props, _ in connections[2]:
        if len(props) < 4 or not isinstance(props[3], str):
            continue
        child, parent, prop = int(props[1]), int(props[2]), props[3]
        if child in nodes_by_id and parent in models and prop == "Lcl Translation":
            bone_of_node[child] = models[parent]
        elif child in curves and parent in bone_of_node and prop.startswith("d|"):
            axes[child] = (bone_of_node[parent], prop[2])
    out: dict[str, dict[str, np.ndarray]] = {}
    for curve_id, (bone, axis) in axes.items():
        if curves.get(curve_id) is not None:
            out.setdefault(bone, {})[axis] = curves[curve_id]
    return out


def main() -> int:
    if not TOOL.is_file() or not TAKE.is_file():
        print("  skipped: retarget_rig or the source take is absent")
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
    with tempfile.TemporaryDirectory(prefix="retarget-face-") as folder:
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
        descriptor = json.loads((rig_folder / "rig.json").read_text(encoding="utf-8"))
        bones = len(descriptor["armatures"][0]["bones"])

        frames = int(json.loads((TAKE.parent / "project.json").read_text(
            encoding="utf-8"))["frames"])
        artifact = room / "face.npz"
        face_artifact(artifact, frames)

        takes = []
        for attempt in (1, 2):
            out = room / f"motion{attempt}.bvh"
            fbx = room / f"motion{attempt}.fbx"
            result = subprocess.run([str(TOOL), "--source", str(TAKE), "--rig", str(rig_folder),
                                     "--map", str(rig_folder / "map.json"),
                                     "--face", str(artifact),
                                     "--interocular", str(INTEROCULAR),
                                     "--out", str(out), "--out-fbx", str(fbx)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  retarget failed (exit {result.returncode}): " +
                      ((result.stderr or result.stdout or "").strip()[-400:] or "no output"))
                return 1
            takes.append((out, fbx))

        joints, _, _, _ = read_bvh(takes[0][0])
        names = [joint["name"] for joint in joints]
        counted = len(names) == bones + 20
        ok &= counted
        print(f"  {len(names)} joints on a {bones}-bone rig (20 appended) -> "
              f"{'OK' if counted else 'FAIL'}")

        head = names.index("jnt_006") if "jnt_006" in names else None
        face = [name for name in ("jaw", "eye.L", "eye.R", "lidUpper.L", "lidUpper.R",
                                  "browInner.L", "browInner.R", "cheek.L", "cheek.R",
                                  "mouthCorner.L", "mouthCorner.R") if name in names]
        parented = head is not None and all(
            joints[names.index(name)]["parent"] == head for name in face)
        ok &= parented
        print(f"  {len(face)} face bones under the head joint -> "
              f"{'OK' if parented else 'FAIL'}")

        # The take's frame: down is -Y, so the jaw sits below the head and the lids mirror
        # in X. This is what proves the face frame was mapped, not merely appended.
        jaw = np.array(joints[names.index("jaw")]["offset"])
        left = np.array(joints[names.index("lidUpper.L")]["offset"])
        right = np.array(joints[names.index("lidUpper.R")]["offset"])
        placed = (jaw[1] < -0.01 and abs(left[0] + right[0]) < 1e-6
                  and abs(left[0] - right[0]) > 0.05 and abs(left[0]) < 0.05)
        ok &= placed
        print(f"  jaw below the head ({jaw[1]:+.4f}), lids mirrored "
              f"({left[0]:+.4f}/{right[0]:+.4f}) -> {'OK' if placed else 'FAIL'}")

        tracks = translations(takes[0][1])
        lid_left = tracks.get("lidUpper.L", {}).get("Y")
        lid_right = tracks.get("lidUpper.R", {}).get("Y")
        rotates_only = all(name not in tracks for name in ("jaw", "eye.L", "eye.R"))
        blink = (lid_left is not None and lid_right is not None
                 and abs(lid_left[BLINK_FRAME] - lid_left[0]) > 0.01
                 and abs(lid_right[BLINK_FRAME] - lid_right[0]) < 1e-6
                 and rotates_only)
        ok &= blink
        moved = abs(lid_left[BLINK_FRAME] - lid_left[0]) if lid_left is not None else 0.0
        print(f"  a left blink moves the left lid {moved:.4f} m and the right one 0.0000, "
              f"jaw/eyes carry rotation only -> {'OK' if blink else 'FAIL'}")

        second = translations(takes[1][1])
        same = (second.get("lidUpper.L", {}).get("Y") is not None
                and np.allclose(second["lidUpper.L"]["Y"], lid_left, atol=0.0))
        ok &= same
        print(f"  the same take twice writes the same tracks -> {'OK' if same else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
