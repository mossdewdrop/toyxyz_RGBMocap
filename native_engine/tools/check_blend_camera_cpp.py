"""Does the Blender bundle put the camera where the reconstruction says it stands?

The bundle is the deliverable a user opens by hand, and its camera is the one thing that was
only ever checked by looking: two 2026-12-02 fixes — the body and the camera standing in two
different worlds, and a transposed world-to-camera matrix — were found and confirmed by eye in
Blender, with nothing in the suite to catch a regression. This check builds a bundle from a
recorded take and reads the scene camera back out of the saved `.blend`:

  * the camera exists and is the scene's camera;
  * its world position is the tracked camera's, transformed by the same Y-up → Z-up basis the
    scene builder uses, at every sampled frame (the reference measurement is 0.0 m);
  * its view direction is the tracked one, within half a degree;
  * its lens is `focal_px · 36 / width`, the intrinsics, not a default.

The expectation is computed from `motion_camera.npz` — the track the export stage writes beside
the take — so what is compared is the *file the bundle claims to carry* against the matrix
Blender actually holds after opening the project.

Skips, saying so, without Blender or the recorded fixture.

usage: check.cmd check_blend_camera_cpp.py
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_path import locate  # noqa: E402
from runtime_names import exe  # noqa: E402

FIXTURE = ROOT / "projects" / "_native_sam_test"
EXPORT = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
BUNDLE = ROOT / "native_engine" / "build_gpu" / "Release" / "blend_bundle.exe"
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"
POSITION_LIMIT = 1e-3     # metres
VIEW_LIMIT_DEG = 0.5

CAMERA = r'''
import bpy, json, sys
path, frames = (sys.argv[sys.argv.index("--") + 1:])[:2]
bpy.ops.wm.open_mainfile(filepath=path)
scene = bpy.context.scene
cam = scene.camera
if cam is None:
    print("CAMERA: " + json.dumps({"missing": True}))
    raise SystemExit(0)
armature = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)

def body_point():
    """Where the take's own root stands, in world space — the origin shift the camera shares."""
    if armature is None:
        return None
    bone = armature.data.bones[0]
    point = armature.matrix_world @ armature.pose.bones[bone.name].head
    return [point.x, point.y, point.z]

print("ARMATURE: " + json.dumps({
    "name": armature.name if armature else None,
    "location": list(armature.location) if armature else None,
    "bones": [b.name for b in armature.data.bones[:4]] if armature else [],
}, ensure_ascii=False))

out = {}
for frame in json.loads(frames):
    scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    matrix = cam.matrix_world
    out[str(frame)] = {
        "location": [matrix[0][3], matrix[1][3], matrix[2][3]],
        "forward": [-matrix[0][2], -matrix[1][2], -matrix[2][2]],
        "lens": cam.data.lens,
        "body": body_point(),
    }
print("CAMERA: " + json.dumps(out))
'''

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def expected_camera(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """World-to-Blender per frame, the view direction, and the lens the intrinsics imply."""
    with np.load(path) as archive:
        track = np.asarray(archive["camera_RT_yup"], dtype=float)
        intrinsics = np.asarray(archive["K"], dtype=float)
        width = int(archive["image_size_hw"][1])
    world = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    cv = np.diag([1.0, -1.0, -1.0, 1.0])
    matrices = np.stack([world @ np.linalg.inv(pose) @ cv for pose in track])
    forward = -matrices[:, :3, 2]
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-12)
    lens = float(intrinsics[0][0][0]) * 36.0 / width
    return matrices, forward, lens


def main() -> int:
    if not EXPORT.is_file() or not BUNDLE.is_file():
        print("  skipped: export_flow or blend_bundle is not built")
        return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed; the bundle cannot be built or opened")
        return 0
    person = FIXTURE / "person_001"
    if not (person / "flow_camera.npz").is_file() \
            or not (person / "flow_world.json").is_file() or not MODEL.is_file():
        print(f"  skipped: the recorded take is absent ({FIXTURE})")
        return 0

    work = Path(tempfile.mkdtemp(prefix="blendcamera_"))
    try:
        project = work / "project"
        project.mkdir()
        # The fixture is a person folder; the bundle wants the project's own manifest for the
        # clip size and rate, which the camera file already carries.
        with np.load(person / "flow_camera.npz") as archive:
            height, width = (int(value) for value in archive["image_size_hw"])
        (project / "project.json").write_text(
            json.dumps({"fps": 30.0, "width": width, "height": height}), encoding="utf-8")
        shutil.copyfile(person / "flow_prediction.npz", project / "flow_prediction.npz")
        shutil.copyfile(person / "flow_camera.npz", project / "flow_camera.npz")
        shutil.copyfile(person / "flow_world.json", project / "flow_world.json")
        # The bundle carries the clip as the camera's background, so it wants the video too.
        if not (person / "input.mp4").is_file():
            print("  skipped: the recorded clip is absent")
            return 0
        shutil.copyfile(person / "input.mp4", project / "input.mp4")

        exported = subprocess.run(
            [str(EXPORT), "--model", str(MODEL),
             "--prediction", str(project / "flow_prediction.npz"),
             "--project", str(project), "--out", str(project / "motion.bvh"),
             "--camera", str(project / "flow_camera.npz"),
             "--world", str(project / "flow_world.json"),
             "--animate-camera", "--origin", "1"],
            capture_output=True, text=True)
        if exported.returncode != 0:
            fail("the export failed: " + exported.stderr.strip()[:300])
            print("FAIL")
            return 1
        track = project / "motion_camera.npz"
        if not track.is_file():
            fail("no motion_camera.npz was written beside the take")
            print("FAIL")
            return 1
        matrices, forward, lens = expected_camera(track)
        frames = list(range(len(matrices)))
        sampled = sorted({0, frames[len(frames) // 2], frames[-1]})

        engine = ROOT / "dist" / "engine"
        if not (engine / exe("blend_export_scene")).exists() and \
                not (engine / "blend_export_scene.py").is_file():
            print("  skipped: the installed engine has no scene builder")
            return 0
        bundled = subprocess.run(
            [str(BUNDLE), "--project", str(project), "--out", str(work / "bundle"),
             "--prediction", str(project / "flow_prediction.npz"), "--model", str(MODEL),
             "--engine", str(engine), "--origin", "--blender", str(blender),
             "--stem", "check"],
            capture_output=True, text=True)
        if bundled.returncode != 0:
            fail("the bundle failed: " + ((bundled.stderr or "") + (bundled.stdout or ""))
                 .strip()[-300:])
            print("FAIL")
            return 1
        saved = work / "bundle" / "check.blend"
        if not saved.is_file():
            fail(f"no {saved.name} in the bundle")
            print("FAIL")
            return 1
        note(f"bundle: {saved.name}, {saved.stat().st_size} bytes; "
             f"camera keys at frames {sampled}")

        script = work / "camera.py"
        script.write_text(CAMERA, encoding="utf-8")
        opened = subprocess.run([str(blender), "--background", "--factory-startup",
                                 "--disable-autoexec", "--python-exit-code", "1",
                                 "--python", str(script), "--", str(saved),
                                 json.dumps(sampled)],
                                capture_output=True, text=True)
        report = None
        for line in (opened.stdout or "").splitlines():
            if line.startswith("ARMATURE: "):
                note("armature: " + line[len("ARMATURE: "):].strip())
            if line.startswith("CAMERA: "):
                report = json.loads(line[len("CAMERA: "):])
        if report is None:
            fail("Blender reported nothing: "
                 + ((opened.stdout or "") + (opened.stderr or ""))[-300:])
            print("FAIL")
            return 1
        if report.get("missing"):
            fail("the .blend has no scene camera")
            print("FAIL")
            return 1

        worst_gap = 0.0
        worst_view = 0.0
        worst_lens = 0.0
        body_gap = 0.0
        for frame in sampled:
            entry = report.get(str(frame))
            if entry is None:
                fail(f"frame {frame} is not in the report")
                continue
            want = matrices[frame][:3, 3]
            got = np.asarray(entry["location"], dtype=float)
            gap = float(np.linalg.norm(got - want))
            worst_gap = max(worst_gap, gap)
            seen = np.asarray(entry["forward"], dtype=float)
            seen /= max(float(np.linalg.norm(seen)), 1e-12)
            cosine = float(np.clip(np.dot(seen, forward[frame]), -1.0, 1.0))
            worst_view = max(worst_view, math.degrees(math.acos(cosine)))
            worst_lens = max(worst_lens, abs(entry["lens"] - lens))
            if frame == 0 and entry.get("body"):
                # Blender is Z-up: the ground plane is x/y, and the body stands 0.8 m along z.
                body_gap = math.hypot(entry["body"][0], entry["body"][1])
        if worst_gap > POSITION_LIMIT:
            fail(f"the camera stands {worst_gap:.4f} m from the track")
        else:
            note(f"camera position: worst {worst_gap:.2e} m from motion_camera.npz")
        if worst_view > VIEW_LIMIT_DEG:
            fail(f"the camera looks {worst_view:.2f} deg off the track")
        else:
            note(f"camera view: worst {worst_view:.3f} deg")
        if worst_lens > 1e-3:
            fail(f"the lens is {worst_lens:.4f} mm off the intrinsics' {lens:.4f} mm")
        else:
            note(f"lens: {lens:.4f} mm from the intrinsics")

        if body_gap > 0.05:
            fail(f"the body's root stands {body_gap:.3f} m off the origin the camera is "
                 f"placed against (the origin shift must reach both)")
        else:
            note(f"body root: {body_gap:.3f} m from the origin at frame 0")

        print("OK" if not FAILED else "FAIL")
        return 0 if not FAILED else 1
    finally:
        if os.environ.get("KEEP_ROOM"):
            print(f"  room kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
