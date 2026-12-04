"""Does `face_arkit.json` key a real head's shape keys?

`face_arkit_export` writes the weights; `face_arkit_import.py` turns them into shape-key animation
inside Blender. This runs both on a licensed head that has the ARKit shapes and measures what
Blender ended up with:

  * the head's shape keys are matched despite the spelling (`eyeBlinkLeft` vs `eyeBlink_L`);
  * a weight that is never lifted gets no keys, and one that is gets a key per frame;
  * at two sample frames the shape-key value equals the document's, to float precision;
  * the scene is left on frame 1 with the first row applied.

The head is downloaded rather than committed (`models/face/README.txt`); without it the check says
so and skips.
"""
from __future__ import annotations

import importlib.util
import json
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

RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
EXPORT = RELEASE / exe("face_arkit_export")
IMPORT = ROOT / "native_engine" / "tools" / "face_arkit_import.py"
HEADS = [ROOT / "models" / "face" / "VRoid_V110_Female_v1.1.3.vrm",
         Path("U:/toyxyz_RGBMocap/example_data/facecap.glb")]

MEASURE = r'''
import json, os, runpy, sys
import bpy

room = os.environ["ARKIT_ROOM"]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(room, "head.glb"))
build = os.path.join(room, "build.json")
sys.argv = ["blender", "--", "--input", os.path.join(room, "face_arkit.json"),
            "--report", build]
try:
    runpy.run_path(os.environ["ARKIT_IMPORT"], run_name="__main__")
except SystemExit as leaving:
    # The importer ends by exiting, which would otherwise stop this measurement.
    if leaving.code not in (0, None):
        raise

head = next(obj for obj in bpy.context.scene.objects
            if obj.type == "MESH" and obj.data.shape_keys is not None)
keys = head.data.shape_keys.key_blocks
out = {"object": head.name, "shape_keys": len(keys), "current_frame": bpy.context.scene.frame_current,
       "frames": {}}
for frame in json.loads(os.environ["ARKIT_FRAMES"]):
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    out["frames"][str(frame)] = {key.name: float(key.value) for key in keys if key.name != "Basis"}
with open(build, "r", encoding="utf-8") as handle:
    out["build"] = json.load(handle)
print("@@ARKITMEASURE@@ " + json.dumps({"object": out["object"], "shape_keys": out["shape_keys"],
                                        "keyed": len(out["build"]["keyed"])}))
with open(os.environ["ARKIT_MEASURE"], "w", encoding="utf-8") as handle:
    json.dump(out, handle, ensure_ascii=False)
'''

ONE_PICK = r'''
import json, os, runpy
from pathlib import Path
import bpy

room = Path(os.environ["ARKIT_ROOM"])
# A scene with nothing in it: the model has to come out of the document's own folder.
bpy.ops.wm.read_factory_settings(use_empty=True)
module = runpy.run_path(os.environ["ARKIT_IMPORT"])
report = module["run"](str(room / "anna_face_arkit.json"))
print("@@ARKITONEPICK@@ " + json.dumps({"keyed": len(report["keyed"]),
                                        "imported": os.path.basename(report["imported_model"]),
                                        "object": report["object"]}))
'''

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def sample_take(room: Path) -> Path:
    """A take that lifts a handful of weights and leaves the rest alone."""
    spec = importlib.util.spec_from_file_location(
        "points", ROOT / "native_engine" / "tools" / "check_face_points_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = module.frame_values(3, jaw_open=0.0, blink_left=0.0)
    lifted = module.frame_values(1, jaw_open=0.8, blink_left=1.0)
    values = np.concatenate([values[:1], lifted, lifted], axis=0)
    source = room / "face_params.npz"
    np.savez(source, values=values.astype(np.float32), valid=np.ones(3, dtype=np.uint8),
             fps=np.float32(30.0))
    return source


def gui_safe() -> None:
    """A Blender GUI script that exits closes Blender; that is what "Run Script" must not do.

    `sys.exit`/`raise SystemExit` may appear only inside the background-only tail, where the
    pipeline wants an exit code.
    """
    for name in ("face_arkit_import.py", "face_points_import.py", "face_rig_import.py"):
        lines = (ROOT / "native_engine" / "tools" / name).read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            stripped = line.strip()
            # Prose in a docstring or a comment names the thing without doing it.
            if not (stripped.startswith("raise SystemExit") or stripped.startswith("sys.exit(")):
                continue
            guard = any("bpy.app.background" in earlier for earlier in lines[max(0, number - 3):number])
            if not guard:
                fail(f"{name}:{number + 1} exits, which closes Blender in the GUI")


def main() -> int:
    if not EXPORT.is_file():
        print("  skipped: face_arkit_export is not built")
        return 0
    gui_safe()
    if FAILED:
        # Nothing below would run: the script under test is the one that would crash Blender.
        print("FAIL")
        return 1
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed")
        return 0
    head = next((path for path in HEADS if path.is_file()), None)
    if head is None:
        print("  skipped: no ARKit head was downloaded (models/face/README.txt)")
        return 0

    room = Path(tempfile.mkdtemp(prefix="arkitimport_"))
    shutil.copy2(head, room / "head.glb")
    params = sample_take(room)
    out = room / "face_arkit.json"
    result = subprocess.run([str(EXPORT), "--face", str(params), "--glb", str(room / "head.glb"),
                             "--out", str(out)], capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        fail("the export failed: " + (result.stderr or result.stdout).strip()[:200])
        print("FAIL")
        return 1
    document = json.loads(out.read_text(encoding="utf-8"))
    names = document["names"]
    rows = np.asarray(document["weights"], dtype=float)

    script = room / "measure.py"
    script.write_text(MEASURE, encoding="utf-8")
    measurement = room / "measure.json"
    environment = dict(os.environ)
    environment.update({"ARKIT_ROOM": str(room), "ARKIT_IMPORT": str(IMPORT),
                        "ARKIT_MEASURE": str(measurement), "ARKIT_FRAMES": json.dumps([1, 2])})
    run = subprocess.run([str(blender), "--background", "--factory-startup",
                          "--disable-autoexec", "--python-exit-code", "1",
                          "--python", str(script)],
                         capture_output=True, text=True, env=environment)
    if not measurement.is_file():
        fail("Blender reported nothing: " + ((run.stdout or "") + (run.stderr or ""))[-300:])
        print("FAIL")
        return 1
    report = json.loads(measurement.read_text(encoding="utf-8"))
    build = report["build"]
    note(f"head: {report['object']} with {report['shape_keys']} shape keys, "
         f"{len(build['keyed'])} weights keyed")

    driven = [name for slot, name in enumerate(names) if float(np.abs(rows[:, slot]).max()) > 0]
    if len(build["keyed"]) != len(driven):
        fail(f"{len(build['keyed'])} weights keyed, {len(driven)} carry motion")
    if build["missing_shape_keys"]:
        fail("the head has no shape key for " + ", ".join(build["missing_shape_keys"][:4]))

    # The head's spelling is not the document's; what matters is that each driven weight found
    # its key and that the key holds the document's value on every sampled frame.
    worst = 0.0
    reached = 0
    for name in driven:
        owner = (build.get("bindings") or {}).get(name)
        if owner is None:
            fail(f"{name} was not bound to a shape key")
            continue
        reached += 1
        for frame, row in (("1", 0), ("2", 1)):
            expected = float(rows[row, names.index(name)])
            worst = max(worst, abs(float(report["frames"][frame].get(owner, -1.0)) - expected))
    note(f"driven weights reached the head: {reached}/{len(driven)}")
    if worst > 1e-4:
        fail(f"a shape key differs from the document by {worst:.2e}")
    else:
        note(f"values agree with the document (worst {worst:.1e})")

    # A weight the take never lifts must not have been keyed — the vocabulary is 52, the motion
    # is a handful.
    silent = [name for slot, name in enumerate(names)
              if float(np.abs(rows[:, slot]).max()) == 0.0]
    bound_silent = [name for name in silent if name in (build.get("bindings") or {})]
    unbound = len([name for name in build.get("left_at_zero") or []])
    note(f"undriven weights left silent: {unbound}/{len(silent)} -> "
         f"{'OK' if not bound_silent else 'FAIL'}")
    if bound_silent:
        fail("an undriven weight was keyed anyway")

    first = build["frames"] and report["current_frame"] == 1
    note(f"the scene is left on frame {report['current_frame']} -> {'OK' if first else 'FAIL'}")
    if not first:
        fail("the importer did not leave the scene on frame 1")

    # One pick is meant to be enough: with an empty scene and the model named for the same take,
    # choosing the JSON imports the model and keys it.
    shutil.copy2(room / "head.glb", room / "anna_head.glb")
    shutil.copy2(out, room / "anna_face_arkit.json")
    one_pick = room / "one_pick.py"
    one_pick.write_text(ONE_PICK, encoding="utf-8")
    picked = subprocess.run([str(blender), "--background", "--factory-startup",
                             "--disable-autoexec", "--python-exit-code", "1",
                             "--python", str(one_pick)],
                            capture_output=True, text=True, env=environment)
    told = None
    for line in (picked.stdout or "").splitlines():
        if line.startswith("@@ARKITONEPICK@@ "):
            told = json.loads(line[len("@@ARKITONEPICK@@ "):])
    auto = (told is not None and told["imported"] == "anna_head.glb"
            and told["keyed"] == len(driven))
    note(f"one pick brings the model with it: {told} -> {'OK' if auto else 'FAIL'}")
    if not auto:
        fail("choosing the JSON did not import the model beside it")

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
