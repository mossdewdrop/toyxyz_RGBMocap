"""Does the FBX carry the camera the take was filmed with, frame for frame?

`export_flow --camera --animate-camera` writes a camera Model under the scene root with
`Lcl Translation` and `Lcl Rotation` curves. Nothing read that back, so the wiring was
covered by one hand measurement (2026-12-01) and could regress silently — and it did, in
a way only a reader sees: `fbx_writer` emits the camera curves only when
`camera.count == count`, and `export_flow` used to set `count` to the *shorter* of the
track and the take, so a track one frame short dropped the whole camera animation while
the export still reported success.

The check builds its own camera file from a recorded project's track (so the image size,
which the fixture's npz does not carry, is known and the focal is testable), exports
twice — a still camera and a travelling one — plus once with a track truncated by three
frames, and reads every file back with the binary FBX parser the suite already uses.

What it asserts, each against the npz rather than against the writer's own formulas:

  * a Camera Model (7000) linked to the scene root with a Camera NodeAttribute whose
    `FocalLength` is `36 · fx / width` from the reconstruction's `K`;
  * translation and rotation curves on the same key grid as the take — 12 keys for a
    12-frame take, never the shorter track's 9;
  * `--camera-move 0` puts the camera at the origin with no motion, and the rotation
    still varies (it is the track's, not the move's);
  * `--camera-move 1` writes the tracked displacement, `C_f − C_0`, in metres;
  * the view direction recovered from the node's Euler keys matches the npz's `+Z`
    row to under half a degree at every frame;
  * a track three frames shorter than the take still animates and holds the last view
    for the tail — the regression above, caused by construction.

usage: check.cmd check_fbx_camera_cpp.py [--project <dir>]
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"

VIEW_LIMIT_DEG = 0.5
POSITION_LIMIT = 5e-4      # metres; the track is float32 in the npz

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def load_parser():
    spec = importlib.util.spec_from_file_location(
        "check_fbx", ROOT / "native_engine" / "tools" / "check_fbx_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bvh_frames(path: Path) -> int:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Frames:"):
            return int(line.split(":", 1)[1])
    raise SystemExit(f"{path.name}: no Frames line")


# --- reading the camera out of the FBX --------------------------------------
def camera_model_and_lens(nodes):
    """The camera's Model name and its lens in millimetres, or (None, None)."""
    objects = [node for node in nodes if node[0] == "Objects"][0]
    model = lens = None
    for name, props, children in objects[2]:
        identifier = int(props[0])
        if name == "Model" and identifier == 7000:
            model = props[1].split(chr(0))[0]
        elif name == "NodeAttribute" and identifier == 7001:
            for child_name, _, grandchildren in children:
                if child_name != "Properties70":
                    continue
                for prop_name, prop, _ in grandchildren:
                    if prop_name == "P" and prop[0] == "FocalLength":
                        lens = float(prop[4])
    return model, lens


def camera_links(nodes) -> list[tuple[str, int, int]]:
    connections = [node for node in nodes if node[0] == "Connections"][0]
    return [(props[0], int(props[1]), int(props[2])) for _, props, _ in connections[2]
            if len(props) >= 3]


def camera_tracks(nodes):
    """Per-axis key arrays for the camera's translation and rotation, or {}."""
    objects = [node for node in nodes if node[0] == "Objects"][0]
    curves = {}
    for name, props, children in objects[2]:
        if name != "AnimationCurve":
            continue
        keys = None
        for child_name, child_props, _ in children:
            if child_name == "KeyValueFloat":
                keys = np.asarray(child_props[0], dtype=float)
        curves[int(props[0])] = keys

    connections = [node for node in nodes if node[0] == "Connections"][0]
    curve_node, curve_axis, node_owner = {}, {}, {}
    for _, props, _ in connections[2]:
        if len(props) < 4:
            continue
        kind, child, parent = props[0], int(props[1]), int(props[2])
        if props[3].startswith("d|"):
            curve_node[child] = parent
            curve_axis[child] = props[3][2]
        else:
            node_owner[child] = (parent, props[3])

    tracks = {}
    for owner, (target, property_name) in node_owner.items():
        if target != 7000:
            continue
        axes = {}
        for axis in "XYZ":
            for curve_id, node in curve_node.items():
                if node == owner and curve_axis[curve_id] == axis:
                    axes[axis] = curves.get(curve_id)
                    break
        tracks[property_name] = axes
    return tracks


def euler_matrix(angles: np.ndarray) -> np.ndarray:
    """The writer's extrinsic XYZ order: R = Rz · Ry · Rx."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


def camera_world(tracks, count: int):
    """(positions (N,3), forward (N,3), rotation present) from the camera's curves."""
    from scipy.spatial.transform import Rotation
    rotation = tracks.get("Lcl Rotation", {})
    translation = tracks.get("Lcl Translation", {})
    positions = np.zeros((count, 3))
    has_rotation = all(rotation.get(axis) is not None for axis in "XYZ")
    forward = np.zeros((count, 3))
    for frame in range(count):
        if all(translation.get(axis) is not None for axis in "XYZ"):
            positions[frame] = [translation[axis][frame] for axis in "XYZ"]
        if has_rotation:
            angles = np.array([rotation[axis][frame] for axis in "XYZ"])
            cell = euler_matrix(angles)
            # The node carries a quarter turn of its own, so the plain view's forward is
            # the stored matrix read back through the swap the writer applied:
            #   cell row0 = basis row2, row1 = basis row1, row2 = -basis row0
            # and basis column 2 is -forward.
            forward[frame] = [cell[2, 2], -cell[1, 2], -cell[0, 2]]
    if has_rotation:
        forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-12)
    return positions, forward, has_rotation


# --- the run ----------------------------------------------------------------
def write_camera(work: Path, source: np.lib.npyio.NpzFile, size: np.ndarray,
                 frames: int | None) -> tuple[Path, np.ndarray]:
    """A camera file the exporter can use, with an image size it can read."""
    poses = source["camera_RT_yup"].astype(np.float32)
    intrinsics = source["K"].astype(np.float32)
    if frames is not None:
        poses, intrinsics = poses[:frames], intrinsics[:frames]
    path = work / ("camera_short.npz" if frames is not None else "camera.npz")
    np.savez(path, camera_RT_yup=poses, K=intrinsics,
             image_size_hw=np.asarray(size, dtype=np.int64))
    # The camera's own centre per frame, which is what the travel is measured between.
    centres = np.zeros((poses.shape[0], 3))
    for frame, pose in enumerate(poses.astype(np.float64)):
        for row in range(3):
            centres[frame, row] = -sum(pose[column, row] * pose[column, 3]
                                       for column in range(3))
    return path, centres


def run_export(project: Path, work: Path, label: str, camera: Path, move: float,
               animate: bool = True) -> tuple[Path, Path, int]:
    bvh_path = work / f"motion_{label}.bvh"
    fbx_path = work / f"motion_{label}.fbx"
    arguments = [str(EXE), "--model", str(MODEL),
                 "--prediction", str(project / "flow_prediction.npz"),
                 "--project", str(project), "--out", str(bvh_path), "--fbx", str(fbx_path),
                 "--camera", str(camera), "--camera-move", f"{move:.6f}"]
    if animate:
        arguments.append("--animate-camera")
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"export_flow failed ({label}):\n{result.stderr}")
    return bvh_path, fbx_path, bvh_frames(bvh_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    arguments = parser.parse_args()
    project = Path(arguments.project)
    if not EXE.is_file():
        print("  skipped: export_flow is not built")
        return 0
    if not (project / "flow_prediction.npz").is_file() or not (
            project / "flow_camera.npz").is_file():
        print(f"  skipped: no recorded take in {project}")
        return 0

    module = load_parser()
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        source = np.load(project / "flow_camera.npz")
        size = (np.asarray(source["image_size_hw"]).ravel()
                if "image_size_hw" in source.files else np.asarray([1080, 1920]))
        camera_path, centres = write_camera(work, source, size, None)
        short_path = write_camera(work, source, size, len(centres) - 3)[0] \
            if len(centres) > 3 else None

        # --- the travelling shot ------------------------------------------
        bvh, fbx, frames = run_export(project, work, "move", camera_path, 1.0)
        note(f"take: {frames} frames; track: {len(centres)} frames; fbx: {fbx.stat().st_size} bytes")
        _, nodes, _ = module.parse(fbx)
        model_name, focal = camera_model_and_lens(nodes)
        if model_name is None or not model_name.startswith("Camera"):
            fail("the FBX has no Camera Model")
            return 1
        links = camera_links(nodes)
        if ("OO", 7001, 7000) not in links:
            fail("the camera's NodeAttribute is not connected to its Model")
        if ("OO", 7000, 900) not in links:
            fail("the camera Model is not connected to the scene root")

        fx = float(source["K"][0][0][0])
        width = int(size[1])
        expected_focal = 36.0 * fx / width
        if focal is None:
            fail("the camera NodeAttribute has no FocalLength")
        elif abs(focal - expected_focal) > 1e-3:
            fail(f"FocalLength is {focal:.4f} mm, not the {expected_focal:.4f} mm K implies")
        else:
            note(f"lens: {focal:.4f} mm from fx {fx:.1f} px over {width}")

        tracks = camera_tracks(nodes)
        for property_name in ("Lcl Translation", "Lcl Rotation"):
            axes = tracks.get(property_name, {})
            counts = {axis: (0 if values is None else len(values)) for axis, values in axes.items()}
            if set(counts) != {"X", "Y", "Z"}:
                fail(f"the camera has no {property_name} track ({counts})")
            elif set(counts.values()) != {frames}:
                fail(f"{property_name} has {counts}, not {frames} keys as the take")
        if FAILED:
            return 1

        positions, forward, has_rotation = camera_world(tracks, frames)
        expected = centres - centres[0]
        expected = np.vstack([expected,
                              np.repeat(expected[-1:], max(0, frames - len(expected)), axis=0)])
        gap = np.abs(positions - expected).max()
        if gap > POSITION_LIMIT:
            fail(f"the translation track is {gap:.3e} m from the tracked path C_f - C_0")
        else:
            note(f"travel: peak {np.linalg.norm(positions, axis=1).max():.4f} m, "
                 f"max|diff| {gap:.1e} m")

        poses = np.asarray(source["camera_RT_yup"], dtype=np.float64)
        tracked = poses[:max(1, len(centres)), 2, :3]
        tracked = np.vstack([tracked, np.repeat(tracked[-1:], frames - len(tracked), axis=0)])
        cosine = np.clip((forward * tracked).sum(axis=1), -1.0, 1.0)
        worst = float(np.degrees(np.arccos(cosine)).max())
        if worst > VIEW_LIMIT_DEG:
            fail(f"the view is {worst:.2f} deg off the tracked camera (limit "
                 f"{VIEW_LIMIT_DEG})")
        else:
            note(f"view: worst {worst:.3f} deg from the npz")

        # --- a still camera -----------------------------------------------
        _, still_fbx, still_frames = run_export(project, work, "still", camera_path, 0.0)
        _, still_nodes, _ = module.parse(still_fbx)
        still_tracks = camera_tracks(still_nodes)
        still_positions, still_forward, still_rotation = camera_world(still_tracks, still_frames)
        spread = float(np.abs(still_positions - still_positions[0]).max())
        if spread > 1e-6:
            fail(f"--camera-move 0 still moves the camera by {spread:.3e} m")
        elif np.linalg.norm(still_positions).max() > 1e-6:
            fail("--camera-move 0 does not leave the camera at the origin")
        else:
            note("still: position constant and at the origin")
        if not still_rotation:
            fail("--camera-move 0 dropped the rotation track (it is the track's, not the move's)")
        else:
            drift = float(np.degrees(np.arccos(np.clip(
                (still_forward * forward).sum(axis=1), -1.0, 1.0))).max())
            if drift > 1e-3:
                fail(f"the rotation track changes with the move ({drift:.3f} deg)")

        # --- a track shorter than the take ---------------------------------
        if short_path is not None and len(centres) > 3:
            _, short_fbx, short_frames = run_export(project, work, "short", short_path, 1.0)
            _, short_nodes, _ = module.parse(short_fbx)
            short_tracks = camera_tracks(short_nodes)
            counts = {axis: len(values) for axis, values in
                      short_tracks.get("Lcl Translation", {}).items() if values is not None}
            if counts and set(counts.values()) != {short_frames}:
                fail(f"a short track writes {counts} keys instead of {short_frames}: the camera "
                     f"animation is dropped when the track is shorter than the take")
            elif not counts:
                fail("a short track writes no camera motion at all")
            else:
                positions, _, _ = camera_world(short_tracks, short_frames)
                tail = positions[-(short_frames - (len(centres) - 3)):]
                hold = float(np.abs(tail - tail[0]).max())
                if hold > 1e-6:
                    fail(f"the tail past a short track moves by {hold:.3e} m instead of holding")
                else:
                    note(f"short track: {short_frames} keys, last view held over the tail")

        # --- without the flag ------------------------------------------------
        bare_bvh = work / "motion_bare.bvh"
        bare_fbx = work / "motion_bare.fbx"
        result = subprocess.run([str(EXE), "--model", str(MODEL),
                                 "--prediction", str(project / "flow_prediction.npz"),
                                 "--project", str(project), "--out", str(bare_bvh),
                                 "--fbx", str(bare_fbx), "--camera", str(camera_path)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            fail(f"export_flow failed without --animate-camera:\n{result.stderr}")
        else:
            _, bare_nodes, _ = module.parse(bare_fbx)
            bare_tracks = camera_tracks(bare_nodes)
            if bare_tracks:
                fail("--camera without --animate-camera still wrote camera curves")

    if FAILED:
        print(f"  {len(FAILED)} problem(s)")
        return 1
    print("  FBX camera: node, lens, key grid, travel, view and the short-track case all read back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
