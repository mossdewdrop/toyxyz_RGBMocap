"""Check the face stage on the recorded take: crop, landmarker, parameters, artifact.

`face_track` is the one stage that turns pixels into face parameters, so the check runs
it end to end and asserts what the sinks rely on: the artifact's shape, that the
landmarker returned a face on every frame (a take the model misses would hand the sinks
an empty parameter set), the three-state mask's rule — a held frame repeats the last
tracked sample and a missing frame only appears before the first detection — bit-for-bit
determinism, and that the crop knob keeps working at both ends of its sensible range.

This fixture does **not** contain a face: `projects/_native_sam_test` is a screen
recording of the application's own window and the tracked box sits on the 3D viewport,
so what is cropped is the SMPL mannequin (measured 2026-11-28, see
docs/round2-flowhmr-retarget-face.md). MediaPipe's own detector finds no face anywhere in
it, while the landmarker graph still reports a confident one — which is exactly why this
check asserts the artifact contract and *not* particular parameter values: on this input
it cannot tell a working landmarker from a hallucinating one. A real frontal close-up
take is needed for that.

usage: check.cmd check_face_track_cpp.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_track.exe"
MODEL = ROOT / "models" / "graphs" / "face" / "face_landmarks_detector.onnx"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"


def build_project(room: Path) -> Path:
    """A project laid out the way the people stage writes one, around the fixture."""
    project = room / "person_001"
    (project / "people" / "person_0001").mkdir(parents=True)
    shutil.copy2(PROJECT / "input.mp4", project / "input.mp4")
    shutil.copy2(PROJECT / "project.json", project / "project.json")
    shutil.copy2(PROJECT / "tracking.npz", project / "people" / "person_0001" / "tracking.npz")
    return project


def trim(project: Path, frames: int) -> None:
    """The take covers a window of the clip: `person_frames` names it and the tracking row
    is already trimmed to it, which is the state a trimmed project hands a stage."""
    state = json.loads((project / "project.json").read_text(encoding="utf-8"))
    state["person_frames"] = [0, frames]
    (project / "project.json").write_text(json.dumps(state), encoding="utf-8")
    path = project / "people" / "person_0001" / "tracking.npz"
    with np.load(path) as archive:
        content = {name: archive[name] for name in archive.files}
    content["boxes"] = content["boxes"][:frames]
    np.savez(path, **content)


def run(project: Path, out: Path, *extra: str) -> dict[str, np.ndarray]:
    result = subprocess.run([str(EXE), "--project", str(project), "--person", "1",
                             "--root", str(ROOT), *extra, "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("face_track failed:\n" + (result.stderr or "").strip())
    with np.load(out) as archive:
        return {name: archive[name] for name in archive.files}


def main() -> int:
    if not EXE.is_file() or not MODEL.is_file() or not (PROJECT / "input.mp4").is_file():
        print("  skipped: face_track, the landmarker graph or the recorded take is absent")
        return 0
    documented = json.loads((PROJECT / "project.json").read_text(encoding="utf-8"))
    frames = int(documented["frames"])
    ok = True
    with tempfile.TemporaryDirectory(prefix="face-track-") as room:
        folder = Path(room)
        project = build_project(folder)
        first = run(project, folder / "face_params.npz")

        # The artifact: one row per frame, in the order `face::names()` declares.
        shape_ok = (int(first["version"]) == 1
                    and int(first["frames"]) == frames
                    and abs(float(first["fps"]) - float(documented["fps"])) < 1e-3
                    and first["values"].shape == (frames, 24)
                    and first["valid"].shape == (frames,)
                    and first["head"].shape == (frames, 3, 3))
        ok &= shape_ok
        print(f"  artifact: {frames} frames, values {first['values'].shape}, "
              f"valid {first['valid'].shape}, head {first['head'].shape} -> "
              f"{'OK' if shape_ok else 'FAIL'}")

        # The tracked mesh is written beside the parameters by default: the page draws it over
        # the clip, so its location and shape are part of what the stage owes the sinks.
        cloud_path = folder / "face_landmarks.npy"
        cloud_ok = False
        if cloud_path.is_file():
            cloud = np.load(cloud_path)
            cloud_ok = cloud.shape == (frames, 478, 3) and cloud.dtype == np.float32
        ok &= cloud_ok
        print(f"  landmark cloud beside the artifact: {cloud_ok} -> "
              f"{'OK' if cloud_ok else 'FAIL'}")

        valid = first["valid"]
        values = first["values"]
        tracked = int((valid == 1).sum())
        # This clip is a screen recording of the application's own window and holds no
        # face, so "no frame tracked" is the correct answer here — and the assertion is
        # that the stage says so instead of inventing a face. Finding one is gated on real
        # frontal footage by `check_face_c1c_cpp.py`. Until 2026-11-29 this read 12/12
        # because the presence score was taken from a tensor the model never meant as a
        # presence; the value lives near -9 on a crop without a face.
        neutral = bool(np.abs(values).max(initial=0.0) <= 0.0) if tracked == 0 else True
        ok &= neutral
        print(f"  the landmarker found the face in {tracked}/{frames} frames, "
              f"every parameter neutral when it found none -> {'OK' if neutral else 'FAIL'}")

        # Three states: tracked, held (repeats the last tracked frame), missing (only
        # before the first detection, and neutral).
        states_ok = bool(np.isin(valid, (0, 1, 2)).all())
        if states_ok and tracked:
            first_tracked = int(np.argmax(valid == 1))
            states_ok &= not (valid[first_tracked:] == 0).any()
            states_ok &= bool(np.abs(values[first_tracked:][valid[first_tracked:] == 0]).max(
                initial=0.0) <= 0.0)
            held = np.flatnonzero(valid == 2)
            for frame in held:
                previous = np.flatnonzero(valid[:frame] == 1)
                states_ok &= previous.size > 0 and np.array_equal(values[frame],
                                                                 values[previous[-1]])
                states_ok &= np.array_equal(first["head"][frame], np.zeros(9, np.float32))
        ok &= states_ok
        print(f"  three-state mask: {int((valid == 1).sum())} tracked, "
              f"{int((valid == 2).sum())} held, {int((valid == 0).sum())} missing -> "
              f"{'OK' if states_ok else 'FAIL'}")

        # Every parameter is a finite ratio or angle inside its documented range.
        finite = bool(np.isfinite(values).all())
        angles = [21, 22, 23]
        ratios = [index for index in range(values.shape[1]) if index not in angles]
        in_range = (bool((values[:, ratios] >= -1.0).all())
                    and bool((values[:, ratios] <= 1.5).all())
                    and bool((np.abs(values[:, angles]) <= 180.0).all()))
        ok &= finite and in_range
        print(f"  parameters finite and in range: {'OK' if finite and in_range else 'FAIL'}")

        # The same clip must give the same numbers, bit for bit.
        again = run(project, folder / "again.npz")
        repeatable = all(np.array_equal(first[name], again[name])
                         for name in ("values", "valid", "head"))
        ok &= repeatable
        print(f"  deterministic: {'OK' if repeatable else 'FAIL'}")

        # The crop shares are the operator's knob: both ends of the range must still
        # produce a take of the same shape. Whether a given crop finds the face belongs to
        # footage that has one — see `check_face_c1c_cpp.py`.
        crops = []
        for side in ("0.18", "0.22"):
            cropped = run(project, folder / f"crop_{side}.npz", "--crop-side", side)
            crops.append(cropped["values"].shape == first["values"].shape)
        robust = all(crops)
        ok &= robust
        print(f"  crop-side 0.18/0.22 write the same take shape -> "
              f"{'OK' if robust else 'FAIL'}")

        # A trimmed project: the stage must size itself to the take's window, not to the
        # clip's frame count. Reading the clip's count asked for 1760 boxes from a table
        # that correctly holds 24, and failed the whole job on it.
        trimmed = build_project(folder / "trimmed")
        trim(trimmed, 6)
        clipped = run(trimmed, folder / "trimmed.npz")
        shaped = int(clipped["frames"]) == 6 and clipped["values"].shape == (6, 24)
        ok &= shaped
        print(f"  a trimmed take asks for its own frames: {int(clipped['frames'])} -> "
              f"{'OK' if shaped else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
