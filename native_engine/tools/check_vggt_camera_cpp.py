"""Diff the native camera stage against the project's recorded `flow_camera.npz`.

The pixels do not reach the network the same way as the Python path: OpenCV's
JPEG round-trip is skipped and PIL's fixed-point bicubic is approximated, so the
comparison is on the solved camera rather than the input tensors. Rotation error
is reported in degrees because that is what the motion stage actually cares about.

usage: python native_engine/tools/check_vggt_camera_cpp.py [--project <dir>] [--gpu]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "vggt_camera.exe"
ROTATION_LIMIT = 2.0  # degrees
TRANSLATION_LIMIT = 0.05  # metres


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=str(ROOT / "projects" / "_native_sam_test" /
                                                 "person_001"))
    parser.add_argument("--gpu", action="store_true")
    options = parser.parse_args()
    project = Path(options.project)
    camera_path = project / "flow_camera.npz"
    if not camera_path.is_file():
        raise SystemExit(f"{project} has no recorded camera")

    import cv2

    capture = cv2.VideoCapture(str(project / "input.mp4"))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    frames = np.stack(frames)

    work = Path(tempfile.mkdtemp(prefix="vggt_camera_"))
    frames_path, out_path = work / "frames.npz", work / "camera.npz"
    np.savez(frames_path, frames=frames)
    command = [str(EXE), "--frames", str(frames_path), "--out", str(out_path)]
    if options.gpu:
        command.append("--gpu")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"vggt_camera failed:\n{result.stderr}")
    print("  " + result.stdout.strip())

    with np.load(out_path) as archive:
        native = {key: archive[key] for key in archive.files}
    with np.load(camera_path) as archive:
        reference = {key: archive[key] for key in archive.files}

    problems = []
    if native["camera_RT_yup"].shape != reference["camera_RT_yup"].shape:
        problems.append(f"shape {native['camera_RT_yup'].shape} != "
                        f"{reference['camera_RT_yup'].shape}")

    rotations = native["camera_RT_yup"][:, :3, :3].astype(np.float64)
    orthonormal = np.abs(rotations @ rotations.transpose(0, 2, 1) -
                         np.eye(3)[None]).max()
    print(f"  rotation orthonormality: {orthonormal:.2e}")
    if orthonormal > 2e-4:
        problems.append("native rotations are not orthonormal")
    if not np.isfinite(native["camera_RT_yup"]).all() or not np.isfinite(native["K"]).all():
        problems.append("native camera contains non-finite values")

    reference_rotation = reference["camera_RT_yup"][:, :3, :3].astype(np.float64)
    relative = rotations @ reference_rotation.transpose(0, 2, 1)
    trace = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    degrees = np.degrees(np.arccos(trace))
    print(f"  rotation vs recorded: mean={degrees.mean():.3f} deg "
          f"max={degrees.max():.3f} deg")
    translation = np.abs(native["camera_RT_yup"][:, :3, 3] -
                         reference["camera_RT_yup"][:, :3, 3]).max()
    intrinsic = np.abs(native["K"] - reference["K"]).max() / (np.abs(reference["K"]).max() or 1.0)
    print(f"  translation vs recorded: max={translation:.3e} m")
    print(f"  intrinsics relative: max={intrinsic:.3e}")
    if degrees.max() > ROTATION_LIMIT:
        problems.append(f"rotation off by {degrees.max():.2f} deg")
    if translation > TRANSLATION_LIMIT:
        problems.append(f"translation off by {translation:.3f} m")

    print("OK" if not problems else "FAIL: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
