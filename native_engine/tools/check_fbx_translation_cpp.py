"""Per-bone translation in the FBX writer — the prerequisite for the expression bones.

Eighteen of the face's twenty expression drives are translations, and until now the writer
emitted a `Lcl Translation` curve only for the root: `if (parent < 0) curves(joint, true, …)`.
`fbx_writer::Take` now carries a per-joint `translate` flag, and a flagged joint gets its own
translation track while every other joint keeps the rigid-offset invariant.

This drives `fbx_probe` with a two-joint take whose child moves, and asserts:

  * the child's `Lcl Translation` curves carry the per-frame positions it was given;
  * the root's own translation track is untouched;
  * without the flag the same take is **rejected** with the offset error — the invariant is
    relaxed for the joints that ask, not for the file;

usage: check.cmd check_fbx_translation_cpp.py
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "fbx_probe.exe"
FRAMES = 4


def load_parser():
    spec = importlib.util.spec_from_file_location(
        "fc", ROOT / "native_engine" / "tools" / "check_fbx_export_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(translating: bool) -> np.ndarray:
    """A root that stays put and a child that slides up the Y axis, frame by frame."""
    names = ["root", "child"]
    parents = np.array([-1, 0], dtype=np.int64)
    rest = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    identity = np.tile(np.eye(3), (2, 1, 1))     # the probe wants (joints, 3, 3)
    tip = np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]])
    frames = np.zeros((FRAMES, 2, 4, 4))
    for frame in range(FRAMES):
        for joint in range(2):
            frames[frame, joint] = np.eye(4)
        frames[frame, 1, 1, 3] = 1.0 + 0.1 * frame     # the child climbs
    payload = {"parents": parents, "rest": rest, "rest_frames": identity, "display": identity,
               "tip": tip, "frames": frames, "fps": np.array([30.0]),
               "names": np.array(names)}
    if translating:
        payload["translate"] = np.array([0.0, 1.0])
    return payload


def translations(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Bone -> axis -> key values, from the `Lcl Translation` curves of the written file."""
    fc = load_parser()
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
    bone_of_node, axis_of_curve = {}, {}
    for name, props, _ in connections[2]:
        if len(props) < 4 or not isinstance(props[3], str):
            continue
        child, parent, prop = int(props[1]), int(props[2]), props[3]
        if child in nodes_by_id and parent in models and prop == "Lcl Translation":
            bone_of_node[child] = models[parent]
        elif child in curves and parent in bone_of_node and prop.startswith("d|"):
            axis_of_curve[child] = (bone_of_node[parent], prop[2])
    out: dict[str, dict[str, np.ndarray]] = {}
    for curve_id, (bone, axis) in axis_of_curve.items():
        if curves.get(curve_id) is not None:
            out.setdefault(bone, {})[axis] = curves[curve_id]
    return out


def main() -> int:
    if not EXE.is_file():
        print("  skipped: fbx_probe is not built")
        return 0
    ok = True
    with tempfile.TemporaryDirectory(prefix="fbx-translate-") as folder:
        room = Path(folder)

        moving = room / "moving.npz"
        np.savez(moving, **fixture(True))
        written = room / "moving.fbx"
        result = subprocess.run([str(EXE), str(moving), str(written)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print("  fbx_probe failed: " + (result.stderr or "").strip()[-300:])
            return 1

        tracks = translations(written)
        child = tracks.get("child", {})
        expected = 1.0 + 0.1 * np.arange(FRAMES)
        carries = bool(child) and all(
            child.get(axis) is not None and np.allclose(child[axis], want, atol=1e-5)
            for axis, want in (("Y", expected), ("X", np.zeros(FRAMES)),
                               ("Z", np.zeros(FRAMES))))
        ok &= carries
        got = np.round(child["Y"], 4).tolist() if "Y" in child else "absent"
        print(f"  the moving bone carries its own track: Y={got} -> "
              f"{'OK' if carries else 'FAIL'}")

        root = tracks.get("root", {})
        rooted = "Y" in root and np.allclose(root["Y"], np.zeros(FRAMES), atol=1e-5)
        ok &= rooted
        print(f"  the root's track is untouched: {'OK' if rooted else 'FAIL'}")

        # The same take without the flag must be refused: the invariant is relaxed for the
        # joints that ask for it, never for the file.
        still = room / "still.npz"
        np.savez(still, **fixture(False))
        refused = room / "still.fbx"
        result = subprocess.run([str(EXE), str(still), str(refused)],
                                capture_output=True, text=True)
        rejected = result.returncode != 0 and "does not hold its offset" in (result.stderr or "")
        ok &= rejected
        print(f"  an unflagged moving bone is refused: rc={result.returncode} -> "
              f"{'OK' if rejected else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
