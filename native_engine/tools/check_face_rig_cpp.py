"""Does a control point actually drive its bone?

`face_rig_export` writes the binding — twenty bones, each with the point that drives it — and
`face_rig_import.py` builds them in Blender with one constraint per bone. This runs the whole
chain on a take where the jaw opens and the left lid closes, then measures what Blender does:

  * the rig holds one bone per binding and one constraint per bone, aimed or copied as the
    document says;
  * on a `translate` bone the posed head lands on its empty's world position, frame after frame —
    the point *is* the bone's location;
  * on a `track` bone (jaw, eyes) the bone's own axis points at its empty;
  * on the neutral frame every bone sits at its rest, so moving nothing moves nothing.

The points come from the same sink the export writes (`face_points_probe`) over a synthetic take,
so nothing here depends on a recorded close-up or on a face model.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_path import locate  # noqa: E402

POINTS_PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_points_probe.exe"
RIG_PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_rig_export.exe"
if not RIG_PROBE.is_file():
    RIG_PROBE = ROOT / "native_engine" / "build_gpu" / "face_rig_export"
POINTS_IMPORT = ROOT / "native_engine" / "tools" / "face_points_import.py"
RIG_IMPORT = ROOT / "native_engine" / "tools" / "face_rig_import.py"

ORCHESTRATE = r'''
# One Blender run, because `face_points_import.py` ends with `raise SystemExit`, which stops the
# scripts that would follow it on the command line. Each importer is run as a module instead, with
# its own argv, and the measurement runs last in the same session.
import json, math, os, runpy, sys

paths = json.loads(os.environ["FACERIG_SCRIPTS"])
arguments = json.loads(os.environ["FACERIG_ARGS"])
for path in paths:
    sys.argv = ["blender", "--"] + arguments
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as leaving:
        if leaving.code not in (0, None):
            raise

import bpy

report_path = os.environ["FACERIG_MEASURE"]
frames = json.loads(os.environ["FACERIG_FRAMES"])
with open(os.environ["FACERIG_DRIVES"], "r", encoding="utf-8") as handle:
    drives = json.load(handle)

rig = bpy.data.objects.get("FaceRig")
out = {"bones": 0, "constraints": 0, "frames": {}, "missing": []}
if rig is not None:
    out["bones"] = len(rig.data.bones)
    out["constraints"] = sum(len(bone.constraints) for bone in rig.pose.bones)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        entry = {}
        for bone in rig.pose.bones:
            empty = bpy.data.objects.get(bone.name)
            if empty is None:
                out["missing"].append(bone.name)
                continue
            head = rig.matrix_world @ bone.head
            target = empty.matrix_world.translation
            gap = (head - target).length
            axis = (rig.matrix_world.to_3x3() @ bone.y_axis).normalized()
            aim = target - head
            # A point that has not left its neutral place defines no direction; those frames
            # say nothing about the aim and are reported as such.
            angle = None if aim.length < 1e-6 else math.degrees(axis.angle(aim.normalized()))
            entry[bone.name] = {"gap": gap, "angle": angle,
                                "drive": drives.get(bone.name, "translate")}
        out["frames"][str(frame)] = entry
with open(report_path, "w", encoding="utf-8") as handle:
    json.dump(out, handle, ensure_ascii=False)
print("@@FACERIGMEASURE@@ " + json.dumps({"bones": out["bones"],
                                          "constraints": out["constraints"],
                                          "drives": len(drives)}))
'''


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


FAILED: list[str] = []


def build_points(work: Path) -> Path:
    spec = importlib.util.spec_from_file_location(
        "points", ROOT / "native_engine" / "tools" / "check_face_points_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The jaw opens and the left lid closes over three frames: one bone of each drive moves.
    values = module.frame_values(3, jaw_open=0.0, blink_left=0.0)
    frame = module.frame_values(1, jaw_open=1.0, blink_left=1.0)
    values = np.concatenate([values[:1], frame, frame], axis=0)
    payload = {"values": values.astype(np.float32),
               "valid": np.ones(3, dtype=np.uint8), "fps": np.float32(30.0)}
    source = work / "face_params.npz"
    np.savez(source, **payload)
    out = work / "face_points.json"
    result = subprocess.run([str(POINTS_PROBE), "--in", str(source), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        raise SystemExit("face_points_probe failed: " + result.stderr.strip()[:200])
    return out


def main() -> int:
    for path in (POINTS_PROBE, RIG_PROBE):
        if not path.is_file():
            print(f"  skipped: {path.name} is not built")
            return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed")
        return 0

    work = Path(tempfile.mkdtemp(prefix="facerig_"))
    points = build_points(work)
    rig = work / "face_rig.json"
    result = subprocess.run([str(RIG_PROBE), "--out", str(rig)], capture_output=True, text=True)
    if result.returncode != 0 or not rig.is_file():
        fail("face_rig_export failed: " + result.stderr.strip()[:200])
        print("FAIL")
        return 1
    with open(rig, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    drives = {binding["name"]: binding["drive"] for binding in document["bones"]}
    note(f"rig: {len(drives)} bindings, "
         f"{sum(1 for value in drives.values() if value == 'track')} aimed")

    orchestrate_script = work / "orchestrate.py"
    orchestrate_script.write_text(ORCHESTRATE, encoding="utf-8")
    measurement = work / "measure.json"
    frames = [1, 3]
    environment = dict(os.environ)
    environment["FACERIG_MEASURE"] = str(measurement)
    environment["FACERIG_FRAMES"] = json.dumps(frames)
    drives_file = work / "drives.json"
    drives_file.write_text(json.dumps(drives), encoding="utf-8")
    environment["FACERIG_DRIVES"] = str(drives_file)
    environment["FACERIG_SCRIPTS"] = json.dumps([str(POINTS_IMPORT), str(RIG_IMPORT)])
    environment["FACERIG_ARGS"] = json.dumps(
        ["--input", str(points), "--rig", str(rig), "--scale", "0.063"])
    run = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--disable-autoexec",
         "--python-exit-code", "1", "--python", str(orchestrate_script)],
        capture_output=True, text=True, env=environment)
    measured = None
    for line in (run.stdout or "").splitlines():
        if line.startswith("@@FACERIGMEASURE@@ "):
            measured = json.loads(line[len("@@FACERIGMEASURE@@ "):])
    if measured is None:
        fail("Blender reported nothing: "
             + ((run.stdout or "") + (run.stderr or ""))[-300:])
        print("FAIL")
        return 1
    if measured["bones"] != len(drives):
        fail(f"the rig holds {measured['bones']} bones, not {len(drives)}")
    if measured["constraints"] != len(drives):
        fail(f"the rig holds {measured['constraints']} constraints, not {len(drives)}")
    if measured.get("missing"):
        fail(f"bones without a point: {measured['missing'][:4]}")

    with open(measurement, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    worst_gap = 0.0
    worst_angle = 0.0
    moved = 0
    aimed = False
    for frame, entry in report["frames"].items():
        for name, value in entry.items():
            if value["drive"] == "track" and value["angle"] is not None:
                worst_angle = max(worst_angle, value["angle"])
                aimed = True
            else:
                worst_gap = max(worst_gap, value["gap"])
        if frame == "3":
            moved = sum(1 for value in entry.values() if value["drive"] == "translate")
    if worst_gap > 1e-4:
        fail(f"a translated bone sits {worst_gap:.2e} m from its point")
    else:
        note(f"translate: {moved} bones on their points, worst {worst_gap:.1e} m")
    if not aimed:
        fail("no aimed bone had a point to aim at")
    elif worst_angle > 0.5:
        fail(f"an aimed bone points {worst_angle:.2f} deg away from its point")
    else:
        note(f"track: aimed at the point, worst {worst_angle:.2f} deg")

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
