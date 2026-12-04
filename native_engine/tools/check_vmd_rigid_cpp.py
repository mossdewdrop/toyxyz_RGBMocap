"""Does a bone the take leaves alone stay where it is?

The VMD writer keys every mapped bone, so a bone that does not move relative to its parent
still gets a key — and what that key says decides whether the model keeps its shape. The
original transfer wrote the take's absolute world orientation, which is only a no-op where a
bone's rest frame is the identity (the spine). Measured on 聖園ミカ with a take that turns
上半身2 by 30 degrees and nothing else, the static children came out twisted — 肩.L by 33.8
degrees and 腕.L by 46.7 — where the take has them rigid. The relative, rest-aligned form
(`K = rest^T · D_ancestor^T · D_bone · rest`) writes the take's *relative* rotation instead,
and the same take reads 30.0 on 上半身2 and 0.0 on every bone under it.

This check is that measurement as a gate. It synthesizes the take on the PMX's own bone
names, exports it, applies it through `mmd_tools` in Blender, and reads every bone's local
rotation against its rest. Blender is the witness, not a dependency of the exporter: the
file is written by `vmd_export` alone, and the check skips (saying so) without Blender or
the PMX fixture.

  * the moved bone's local delta is the 30 degrees the take asked for (within half a degree);
  * every other bone in the chain — including the ones whose rest frames differ most, 肩.L and
    腕.L — is within half a degree of its rest.

usage: check.cmd check_vmd_rigid_cpp.py
"""
from __future__ import annotations

import os
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from blender_path import locate  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "vmd_export.exe"
PMX_CANDIDATES = (
    EXAMPLE / "聖園ミカ_配布_ver1.1" / "聖園ミカ_軽装_ver1.1.pmx",
    EXAMPLE / "mmd" / "杏山カズサ.pmx",
)

# The granted eyes, 全ての親 and the IK bones are what the writer refuses; this take is about
# the ordinary body chain, so it carries only what a body chain needs plus the legs the scale
# is measured from.
HIERARCHY = [
    ("センター", None), ("上半身", "センター"), ("上半身2", "上半身"), ("首", "上半身2"),
    ("頭", "首"), ("下半身", "センター"), ("左足", "下半身"), ("左足首", "左足"),
    ("左肩", "上半身2"), ("左腕", "左肩"), ("左ひじ", "左腕"),
]
# mmd_tools renames the standard bones on import (左足 → 足.L). The take keeps the PMX's own
# names; only the Blender-side half of this check needs the renamed ones.
RENAMED = {"左足": "足.L", "左足首": "足首.L", "右足": "足.R", "右足首": "足首.R",
           "左肩": "肩.L", "左腕": "腕.L", "左ひじ": "ひじ.L"}
MOVED = "上半身2"
ASKED = 30.0
FRAMES = 3
TOUCHED = 0.5

REST = r'''
import addon_utils, bpy, json, sys
pmx = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable("bl_ext.blender_org.mmd_tools", default_set=True, persistent=True)
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, clean_model=True,
                               types={"ARMATURE"}, log_level="ERROR")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
out = {}
for bone in arm.data.bones:
    out[bone.name] = {"parent": bone.parent.name if bone.parent else None,
                      "head": [round(v, 8) for v in bone.head_local]}
print("REST: " + json.dumps(out, ensure_ascii=False))
'''

APPLY = r'''
import addon_utils, bpy, json, math, sys
pmx, vmd, names_json, frame = (sys.argv[sys.argv.index("--") + 1:])[:4]
names = json.loads(names_json)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable("bl_ext.blender_org.mmd_tools", default_set=True, persistent=True)
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, clean_model=True,
                               types={"ARMATURE"}, log_level="ERROR")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
rest_local = {}
for bone in arm.data.bones:
    own = bone.matrix_local.to_quaternion()
    parent = bone.parent
    rest_local[bone.name] = (parent.matrix_local.to_quaternion().inverted() @ own
                             if parent else own)
bpy.context.view_layer.objects.active = arm
for other in bpy.context.selected_objects:
    other.select_set(False)
arm.select_set(True)
bpy.ops.mmd_tools.import_vmd(filepath=vmd, scale=0.08, bone_mapper="PMX",
                             update_scene_settings=False)
# A VMD frame N lands on Blender frame N+1.
bpy.context.scene.frame_set(int(frame) + 1)
bpy.context.view_layer.update()

def local(name):
    bone = arm.data.bones[name]
    own = arm.pose.bones[name].matrix.to_quaternion()
    parent = bone.parent
    if parent is None:
        return own
    return arm.pose.bones[parent.name].matrix.to_quaternion().inverted() @ own

report = {}
for name in names:
    bone = arm.data.bones.get(name)
    if bone is None or name not in rest_local:
        continue
    delta = local(name).rotation_difference(rest_local[name]).angle
    delta = min(delta, 2.0 * math.pi - delta)
    report[name] = round(math.degrees(delta), 3)
print("MEASURE: " + json.dumps(report, ensure_ascii=False))
'''

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def run_blender(blender: Path, script: Path, arguments: list[str]) -> str:
    result = subprocess.run([str(blender), "--background", "--factory-startup",
                             "--disable-autoexec", "--python-exit-code", "1",
                             "--python", str(script), "--", *arguments],
                            capture_output=True, text=True)
    return result.stdout or ""


def synthetic_take(rest: dict, hierarchy: list, moved: str, frames: int) -> str:
    children = {name: [] for name, _ in hierarchy}
    root = None
    for name, parent in hierarchy:
        if parent is None:
            root = name
        else:
            children[parent].append(name)

    def blender_name(name: str) -> str:
        return RENAMED.get(name, name)

    text = ["HIERARCHY"]

    def emit(name: str, indent: int) -> None:
        bone = rest[blender_name(name)]
        parent = next(p for n, p in hierarchy if n == name)
        if parent is None:
            offset = bone["head"]
        else:
            above = rest[blender_name(parent)]["head"]
            offset = [bone["head"][k] - above[k] for k in range(3)]
        kind = "ROOT" if parent is None else "JOINT"
        channels = ("Xposition Yposition Zposition Xrotation Yrotation Zrotation"
                    if parent is None else "Xrotation Yrotation Zrotation")
        text.append(f"{'  ' * indent}{kind} {name}")
        text.append(f"{'  ' * indent}{{")
        text.append(f"{'  ' * indent}  OFFSET {offset[0]:.8f} {offset[1]:.8f} {offset[2]:.8f}")
        text.append(f"{'  ' * indent}  CHANNELS {len(channels.split())} {channels}")
        for child in children[name]:
            emit(child, indent + 1)
        text.append(f"{'  ' * indent}}}")

    emit(root, 0)
    text += ["MOTION", f"Frames: {frames}", "Frame Time: 0.0333333333"]
    for frame in range(frames):
        row = []
        for name, parent in hierarchy:
            if parent is None:
                row += ["0", "0", "0"]
            row += ["30" if (name == moved and frame == 1) else "0", "0", "0"]
        text.append(" ".join(row))
    return "\n".join(text) + "\n"


def main() -> int:
    if not EXE.is_file():
        print("  skipped: vmd_export is not built")
        return 0
    pmx = next((path for path in PMX_CANDIDATES if path.is_file()), None)
    if pmx is None:
        print("  skipped: no PMX fixture on this machine")
        return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed; the file cannot be applied to a model")
        return 0

    work = Path(tempfile.mkdtemp(prefix="vmdrigid_"))
    (work / "rest.py").write_text(REST, encoding="utf-8")
    (work / "apply.py").write_text(APPLY, encoding="utf-8")

    dumped = run_blender(blender, work / "rest.py", [str(pmx)])
    rest = None
    for line in dumped.splitlines():
        if line.startswith("REST: "):
            rest = json.loads(line[len("REST: "):])
    if rest is None:
        print("  Blender reported no bone rest data: " + dumped[-300:])
        print("FAIL")
        return 1
    missing = [name for name, _ in HIERARCHY if RENAMED.get(name, name) not in rest]
    if missing:
        note(f"this model lacks {missing}; the synthetic chain cannot be built")
        print("  skipped: the fixture's bones do not match the chain")
        return 0

    take = work / "take.bvh"
    take.write_text(synthetic_take(rest, HIERARCHY, MOVED, FRAMES), encoding="utf-8")
    vmd = work / "take.vmd"
    exported = subprocess.run([str(EXE), "--pmx", str(pmx), "--take", str(take),
                              "--out", str(vmd)], capture_output=True, text=True)
    if exported.returncode != 0 or not vmd.is_file():
        print("  the export failed: " + exported.stderr.strip()[:300])
        print("FAIL")
        return 1
    note("exported: " + " ".join(exported.stdout.split())[:150])

    names = [RENAMED.get(name, name) for name, _ in HIERARCHY]
    measured = run_blender(blender, work / "apply.py",
                           [str(pmx), str(vmd), json.dumps(names), "1"])
    report = None
    for line in measured.splitlines():
        if line.startswith("MEASURE: "):
            report = json.loads(line[len("MEASURE: "):])
    if report is None:
        print("  Blender reported no measurement: " + measured[-300:])
        print("FAIL")
        return 1

    note("local delta vs rest, degrees: "
         + json.dumps(report, ensure_ascii=False, sort_keys=True))
    moved_name = RENAMED.get(MOVED, MOVED)
    asked = report.get(moved_name)
    if asked is None or abs(asked - ASKED) > TOUCHED:
        fail(f"{moved_name} reads {asked} deg, not the {ASKED} the take asked for")
    else:
        note(f"{moved_name}: {asked} deg, as the take asked")
    for name, value in report.items():
        if name == moved_name:
            continue
        if value > TOUCHED:
            fail(f"{name} moves {value} deg although the take leaves it still")

    if FAILED:
        print(f"  {len(FAILED)} problem(s)")
        print("FAIL")
        return 1
    print("  a bone the take does not move is not keyed with a rotation: OK")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
