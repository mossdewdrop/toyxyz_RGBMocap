"""Compare the C++ placement fit with `mocap/flow_placement.placement_fit`.

Both implementations get the same pelvis track, camera track and SAM anchors; the
scene heading, the constant offset, the camera height and the anchor residual have
to agree, and so does the placed motion the export reads.

The synthetic scene is built from a known offset and camera height, so the check
also asserts the fit recovers what was put in.

usage: python native_engine/tools/check_placement_cpp.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "place_motion.exe"
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"
FRAMES = 12
ANCHOR_FRAMES = [0, 2, 5, 7, 9, 11]
TRUE_OFFSET = np.array([0.70, 0.35, -1.40])
TRUE_HEIGHT = 1.60
INTRINSIC = np.array([[800.0, 0.0, 960.0], [0.0, 800.0, 540.0], [0.0, 0.0, 1.0]])


def yaw(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)],
                         [0.0, 1.0, 0.0],
                         [-np.sin(angle), 0.0, np.cos(angle)]])
    # The y-up camera convention the pipeline stores: look along world -Z, up +Y.
    return rotation @ np.diag([1.0, -1.0, -1.0])


def main() -> int:
    for required in (EXE, MODEL):
        if not required.is_file():
            print(f"  skipped: {required} is missing")
            return 0
    sys.path.insert(0, str(ROOT / "_legacy_python"))
    from mocap import flow_placement, smpl_numpy

    body = smpl_numpy.Model(MODEL)
    rest = body.j_shaped(np.zeros((1, 16), np.float32))[0, 0].astype(np.float64)

    # One actor walking away from the camera, seen by a take camera that is not the
    # scene camera, so the heading transport is exercised.
    frame_index = np.arange(FRAMES, dtype=np.float64)
    pelvis = np.stack([-0.30 + 0.05 * frame_index,
                       np.full(FRAMES, 0.96),
                       2.00 + 0.04 * frame_index], axis=1).astype(np.float64)
    take_rotation = yaw(24.0)
    cameras = np.tile(np.eye(4), (FRAMES, 1, 1))
    cameras[:, :3, :3] = take_rotation
    cameras[:, :3, 3] = [0.13, -0.02, 0.0]
    scene_first = yaw(-41.0)

    # Anchors: where the placed pelvis really sits in the take camera, plus a fixed
    # 5 mm per-anchor wobble so the median and the residual are both meaningful.
    shared = flow_placement.wv_rotation(scene_first)
    local = flow_placement.wv_rotation(take_rotation)
    transport = shared @ local.T
    scene_cameras = cameras[:, :3, :3] @ shared.T
    wobble = np.random.default_rng(7).normal(scale=0.005, size=(len(ANCHOR_FRAMES), 3))
    anchors = []
    for slot, frame in enumerate(ANCHOR_FRAMES):
        world = pelvis[frame] @ transport.T + TRUE_OFFSET
        point = scene_cameras[frame] @ (world - np.array([0.0, TRUE_HEIGHT, 0.0]))
        anchors.append([frame, *(point + wobble[slot])])
    anchors = np.asarray(anchors, dtype=np.float64)

    work = Path(tempfile.mkdtemp(prefix="placement_cpp_"))
    output = work / "out"
    output.mkdir()
    # Everything crosses the archive as float32, exactly as the stages store it, and
    # the reference is given those same rounded numbers.
    cameras32 = cameras.astype(np.float32)
    anchors32 = anchors.astype(np.float32)
    trans32 = (pelvis - rest).reshape(1, FRAMES, 3).astype(np.float32)
    scene_first32 = scene_first.astype(np.float32)
    pelvis_reference = trans32[0].astype(np.float64) + rest
    expected = flow_placement.placement_fit(
        pelvis_reference, anchors32.astype(np.float64), cameras32.astype(np.float64),
        scene_first32.astype(np.float64))

    np.savez(output / "flow_camera.npz",
             camera_RT_yup=cameras32,
             K=np.tile(INTRINSIC, (FRAMES, 1, 1)).astype(np.float32))
    (output / "flow_placement.json").write_text(json.dumps({
        "camera_pelvis": anchors32.tolist(),
        "intrinsics": INTRINSIC.tolist(),
        "method": "check fixture",
    }), encoding="utf-8")
    np.savez(work / "scene_camera.npz",
             camera_RT_yup=np.stack([np.block([[scene_first32, np.zeros((3, 1))],
                                               [np.zeros((1, 3)), np.ones((1, 1))]])
                                     .astype(np.float32)]))
    root = np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (FRAMES, 52, 1))
    np.savez(work / "prediction.npz",
             trans=trans32,
             rot6d=root.reshape(1, FRAMES, 52, 6).astype(np.float32),
             shapes=np.zeros((1, 1, 16), np.float32))

    command = [str(EXE), "--project", str(work), "--root", str(work), "--person", "1",
               "--out-dir", str(output), "--prediction", str(work / "prediction.npz"),
               "--model", str(MODEL), "--scene-camera", str(work / "scene_camera.npz")]
    dry = subprocess.run(command + ["--dry-run"], capture_output=True, text=True)
    if dry.returncode != 0:
        raise SystemExit(f"place_motion failed:\n{dry.stderr}")
    print("  " + dry.stdout.strip().replace("\n", "\n  "))
    match = re.search(r"offset=\(([-\d.]+) ([-\d.]+) ([-\d.]+)\) height=([-\d.]+) "
                      r"residual mean=([-\d.]+) max=([-\d.]+)", dry.stdout)
    if match is None:
        raise SystemExit("place_motion did not report a fit")
    offset = np.array([float(match.group(1)), float(match.group(2)), float(match.group(3))])
    height = float(match.group(4))
    residual_mean = float(match.group(5))
    residual_max = float(match.group(6))

    problems = []
    comparisons = (
        ("offset", offset, np.asarray(expected["offset"])),
        ("camera height", np.array([height]), np.array([expected["camera_height"]])),
        ("residual mean", np.array([residual_mean]),
         np.array([expected["anchor_residual_m"]["mean"]])),
        ("residual max", np.array([residual_max]),
         np.array([expected["anchor_residual_m"]["maximum"]])),
    )
    for name, got, want in comparisons:
        difference = float(np.abs(np.asarray(got) - np.asarray(want)).max())
        if difference > 2e-4:
            problems.append(f"{name} differs from the reference by {difference:.2e}")
    print(f"  fit: offset={np.round(offset, 4).tolist()} height={height:.4f} "
          f"residual={residual_mean:.5f}/{residual_max:.5f} -> "
          f"{'OK' if not problems else 'FAIL'}")
    # The synthetic scene must come back out of the fit; the 5 mm anchor wobble is
    # what the median absorbs, so the recovery is only as tight as that noise.
    if abs(offset[0] - TRUE_OFFSET[0]) > 5e-3 or abs(offset[2] - TRUE_OFFSET[2]) > 5e-3:
        problems.append("the fitted XZ offset does not recover the synthetic one")
    if abs(height - (TRUE_HEIGHT - TRUE_OFFSET[1])) > 5e-3:
        problems.append("the fitted camera height does not recover the synthetic one")

    # The placed motion the export reads has to match the reference transform too.
    placed = subprocess.run(command, capture_output=True, text=True)
    if placed.returncode != 0:
        raise SystemExit(f"place_motion failed:\n{placed.stderr}")
    written = np.load(output / "placed_prediction.npz")
    transport = expected["rotation"]
    want_trans = pelvis_reference @ transport.T - rest + expected["offset"]
    got_trans = written["trans"][0].astype(np.float64)
    error = np.abs(got_trans - want_trans).max()
    print(f"  placed trans: max |c++ - reference| = {error:.2e} -> "
          f"{'OK' if error < 2e-4 else 'FAIL'}")
    if error >= 2e-4:
        problems.append(f"placed trans differs by {error}")
    identity_rot6d = np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (FRAMES, 1))
    want_root = smpl_numpy.matrix_to_rot6d(
        np.einsum("ij,tjk->tik", transport,
                  smpl_numpy.rot6d_to_matrix(identity_rot6d).reshape(FRAMES, 3, 3)))
    root_error = np.abs(written["root_rot6d"][0] - want_root).max()
    print(f"  placed root rotation: max |c++ - reference| = {root_error:.2e} -> "
          f"{'OK' if root_error < 2e-5 else 'FAIL'}")
    if root_error >= 2e-5:
        problems.append(f"placed root rotation differs by {root_error}")
    for dropped in ("local_joints_positions", "smooth_root_pos", "pelvis_world"):
        if dropped in written.files:
            problems.append(f"{dropped} should be dropped from the placed motion")

    for problem in problems:
        print(f"  FAIL: {problem}")
    print("OK" if not problems else "FAIL")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
