"""Check the intrinsics the FlowHMR token stage feeds to SAM and to placement.

The reference takes the element-wise median of the frames whose calibration is
usable and refuses a track with none of them (`_moving_camera_intrinsics` in
`mocap/flow_backend.py`). The stage exposes the same rule through
`--intrinsics-probe`, so this check drives it against synthetic tracks and
compares with the reference's own numpy expression.

usage: check.cmd check_flow_intrinsics_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "flowhmr_project.exe"


def reference(track: np.ndarray) -> np.ndarray | None:
    """Upstream's rule, written the way `flow_backend.py` writes it."""
    matrices = np.asarray(track, dtype=np.float64)
    valid = (np.isfinite(matrices).all(axis=(1, 2))
             & (matrices[:, 0, 0] > 0)
             & (matrices[:, 1, 1] > 0)
             & np.isclose(matrices[:, 2], [0.0, 0.0, 1.0]).all(axis=1))
    if not valid.any():
        return None
    return np.median(matrices[valid], axis=0).astype(np.float32)


def write_camera(path: Path, track: np.ndarray, space: str | None = "original_frame",
                 size: tuple[int, int] | None = (1080, 1920)) -> None:
    fields: dict[str, np.ndarray] = {"K": track.astype(np.float32)}
    if space is not None:
        fields["k_space"] = np.array(space)
    if size is not None:
        fields["image_size_hw"] = np.array(size, dtype=np.int64)
    np.savez(path, **fields)


def run(camera: Path, size: str | None = None) -> tuple[int, str]:
    arguments = [str(EXE), "--intrinsics-probe", str(camera)]
    if size is not None:
        arguments.extend(["--intrinsics-size", size])
    result = subprocess.run(arguments, capture_output=True, text=True)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def parsed(text: str) -> np.ndarray | None:
    for line in text.splitlines():
        if line.startswith("intrinsics:"):
            values = [float(value) for value in line.split()[1:]]
            if len(values) == 9:
                return np.array(values, dtype=np.float64)
    return None


def main() -> int:
    if not EXE.is_file():
        print("  skipped: flowhmr_project is not built")
        return 0

    frames = 12
    base = np.array([[900.0, 0.0, 960.0],
                     [0.0, 902.0, 540.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    track = np.repeat(base[None], frames, axis=0)
    # A drifting focal gives the median something to choose between.
    track[:, 0, 0] = 900.0 + np.arange(frames) * 4.0
    track[:, 1, 1] = 902.0 + np.arange(frames)[::-1] * 2.0

    ok: list[bool] = []
    with tempfile.TemporaryDirectory(prefix="intrinsics-") as room:
        folder = Path(room)

        # Every frame usable: the median is numpy's, element by element.
        clean = track.copy()
        camera = folder / "clean.npz"
        write_camera(camera, clean)
        code, text = run(camera)
        got, want = parsed(text), reference(clean)
        same = code == 0 and got is not None and want is not None and np.allclose(got, want.reshape(-1), rtol=1e-6, atol=1e-4)
        ok.append(same)
        print(f"  all frames usable: {'median matches' if same else 'MISMATCH'} -> "
              f"{'OK' if same else 'FAIL'}")

        # Mixed validity: NaN, a zero focal and a broken bottom row are all skipped.
        mixed = clean.copy()
        mixed[1] = np.nan
        mixed[4, 0, 0] = 0.0
        mixed[6, 2] = [0.1, 0.0, 1.0]
        mixed[9, 1, 1] = -3.0
        camera = folder / "mixed.npz"
        write_camera(camera, mixed)
        code, text = run(camera)
        got, want = parsed(text), reference(mixed)
        # Upstream's isclose tolerance is tighter than a tenth of a pixel; the frame
        # with the broken bottom row must not survive.
        same = code == 0 and got is not None and want is not None and np.allclose(got, want.reshape(-1), rtol=1e-6, atol=1e-4)
        skipped = same and abs(got[2] - 960.0) < 1e-4
        ok.append(same and skipped)
        print(f"  mixed validity: {frames - 4} of {frames} frames used -> "
              f"{'OK' if same and skipped else 'FAIL'}")

        # One usable frame is the answer, not a refusal.
        single = np.full((frames, 3, 3), np.nan)
        single[5] = base
        camera = folder / "single.npz"
        write_camera(camera, single)
        code, text = run(camera)
        got = parsed(text)
        same = code == 0 and got is not None and np.allclose(got, base.reshape(-1), rtol=1e-6, atol=1e-4)
        ok.append(same)
        print(f"  a single usable frame: {'used' if same else 'not used'} -> "
              f"{'OK' if same else 'FAIL'}")

        # Nothing usable is refused, with the reference's reason.
        empty = np.full((frames, 3, 3), np.nan)
        camera = folder / "empty.npz"
        write_camera(camera, empty)
        code, text = run(camera)
        refused = code != 0 and "no valid original-frame intrinsics" in text
        ok.append(refused)
        print(f"  no usable frame: {'refused' if refused else 'accepted'} -> "
              f"{'OK' if refused else 'FAIL'}")

        # A track that is not in the original frame is refused before any median.
        camera = folder / "space.npz"
        write_camera(camera, clean, space="vggt_input_frame")
        code, text = run(camera)
        refused = code != 0 and "not in the original frame" in text
        ok.append(refused)
        print(f"  resized-frame track: {'refused' if refused else 'accepted'} -> "
              f"{'OK' if refused else 'FAIL'}")

        # A shared camera solved at another resolution is refused for this take.
        camera = folder / "size.npz"
        write_camera(camera, clean, size=(720, 1280))
        code, text = run(camera, size="1920x1080")
        refused = code != 0 and "different resolution" in text
        ok.append(refused)
        print(f"  resolution mismatch: {'refused' if refused else 'accepted'} -> "
              f"{'OK' if refused else 'FAIL'}")

        code, text = run(camera, size="1280x720")
        accepted = code == 0 and parsed(text) is not None
        ok.append(accepted)
        print(f"  matching resolution: {'accepted' if accepted else 'refused'} -> "
              f"{'OK' if accepted else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
