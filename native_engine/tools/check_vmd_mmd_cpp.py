"""Does the written VMD pose the model the way a body moves?

The exporter's own forward kinematics reproduces its own keys by construction, so it cannot catch a
key written in the wrong frame — which is exactly what collapsed a real take on a real PMX: a take
of zeros produced a rest pose, every real take produced a tangle. The frame convention lives in the
file, so the only honest witness is MMD's own bone maths; `mmd_tools` implements them, and Blender
runs it.

Blender is a *witness* here, not a dependency of the exporter: the file is written by `vmd_export`
alone (it derives the model's rest frames from the PMX itself), and this check skips when Blender
or the PMX fixture is absent, saying so.

  * the pose matrices are finite;
  * the head sits above the hips, and the hips at their rest height — a tangle collapses both;
  * no body bone is twisted more than 120 degrees from its rest orientation — measured, not
    guessed: the reference implementation's own rest frames give 75 degrees on this take (the
    recording bends at the waist), while a key in the wrong frame gives about 180 on many bones.

usage: check.cmd check_vmd_mmd_cpp.py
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
TAKE = Path(r"E:\toyxyz_RGBMocap\projects\_e2e_test\motion.bvh")
# The root chain carries the take's own yaw (this recording faces ~141 degrees away), so a body
# bone's *local* twist is measured below it: the spine and the limbs.
BODY = ["上半身", "上半身2", "首", "頭",
        "左腕", "左ひじ", "左手首", "右腕", "右ひじ", "右手首",
        "下半身", "左足", "左ひざ", "左足首", "右足", "右ひざ", "右足首"]

SCRIPT = r'''
import addon_utils, bpy, json, math, os, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
pmx, vmd, frame = argv[0], argv[1], int(argv[2])

bpy.ops.wm.read_factory_settings(use_empty=True)
# Factory settings disable extensions, so the add-on is enabled after the reset.
addon_utils.enable("bl_ext.blender_org.mmd_tools", default_set=True, persistent=True)
bpy.ops.mmd_tools.import_model(filepath=pmx, scale=0.08, clean_model=True,
                               types={"MESH", "ARMATURE"}, log_level="ERROR")
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
rest = {bone.name: (arm.matrix_world @ bone.head_local) for bone in arm.data.bones}
rest_rot = {bone.name: bone.matrix_local.to_quaternion() for bone in arm.data.bones}

bpy.context.view_layer.objects.active = arm
for other in bpy.context.selected_objects:
    other.select_set(False)
arm.select_set(True)
bpy.ops.mmd_tools.import_vmd(filepath=vmd, scale=0.08, bone_mapper="PMX",
                             update_scene_settings=False)
bpy.context.scene.frame_set(frame)
bpy.context.view_layer.update()

finite = True
worst = 0.0
worst_bone = ""
for bone in arm.data.bones:
    name = bone.name
    posed = arm.pose.bones.get(name)
    if posed is None:
        continue
    for row in posed.matrix:
        for value in row:
            if not math.isfinite(value):
                finite = False
    # The bone's own twist against its rest twist: the take's root yaw cancels, and what is left
    # is exactly what a key written in the wrong frame inflates.
    parent = bone.parent
    if parent is None:
        rest_local = rest_rot[name]
        posed_local = posed.matrix.to_quaternion()
    else:
        rest_local = rest_rot[parent.name].inverted() @ rest_rot[name]
        posed_local = (arm.pose.bones[parent.name].matrix.inverted() @ posed.matrix).to_quaternion()
    delta = posed_local.rotation_difference(rest_local).angle
    delta = min(delta, 2.0 * math.pi - delta)   # the shortest way round
    if name in BODY_SET and delta > worst:
        worst, worst_bone = delta, name

positions = {name: (arm.matrix_world @ arm.pose.bones[name].head)
             for name in ("頭", "センター") if name in arm.pose.bones}
head = positions.get("頭")
hips = positions.get("センター")
span = rest["頭"].z - rest["センター"].z if "頭" in rest and "センター" in rest else 0.0
print("VMD_MMD: " + json.dumps({
    "bones": len(arm.data.bones),
    "finite": finite,
    "head_above_hips": None if head is None or hips is None else round(head.z - hips.z, 4),
    "rest_span": round(span, 4),
    "hips_height": None if hips is None else round(hips.z, 4),
    "rest_hips_height": round(rest["センター"].z, 4) if "センター" in rest else None,
    "worst_body_deg": round(math.degrees(worst), 2),
    "worst_bone": worst_bone,
}, ensure_ascii=False))
'''

HEADER = SCRIPT.replace('BODY_SET', json.dumps(BODY))


def main() -> int:
    if not EXE.is_file():
        print("  skipped: vmd_export is not built")
        return 0
    pmx = next((path for path in PMX_CANDIDATES if path.is_file()), None)
    if pmx is None:
        print("  skipped: no PMX fixture on this machine")
        return 0
    if not TAKE.is_file():
        print(f"  skipped: the recorded take is absent ({TAKE})")
        return 0
    blender = locate(ROOT)
    if blender is None:
        print("  skipped: Blender is not installed; the file cannot be applied to a model")
        return 0

    work = Path(tempfile.mkdtemp(prefix="vmdmmd_"))
    vmd = work / "take.vmd"
    exported = subprocess.run([str(EXE), "--pmx", str(pmx), "--take", str(TAKE),
                               "--out", str(vmd)], capture_output=True, text=True)
    if exported.returncode != 0 or not vmd.is_file():
        print(f"  the export failed: {exported.stderr.strip()[:200]}")
        print("FAIL")
        return 1
    print("  exported: " + " ".join(exported.stdout.split())[:160])

    script = work / "apply.py"
    script.write_text(HEADER, encoding="utf-8")
    result = subprocess.run([str(blender), "--background", "--factory-startup",
                             "--disable-autoexec", "--python-exit-code", "1",
                             "--python", str(script), "--", str(pmx), str(vmd), "3"],
                            capture_output=True, text=True)
    report = None
    for line in (result.stdout or "").splitlines():
        if line.startswith("VMD_MMD: "):
            report = json.loads(line[len("VMD_MMD: "):])
    if report is None:
        print("  Blender reported nothing: " + ((result.stdout or "") + (result.stderr or ""))[-300:])
        print("FAIL")
        return 1

    span = report.get("rest_span") or 0.0
    above = report.get("head_above_hips")
    hips_height = report.get("hips_height")
    rest_height = report.get("rest_hips_height") or 0.0
    upright = above is not None and span > 0 and above > 0.5 * span
    grounded = (hips_height is not None and rest_height > 0
                and abs(hips_height - rest_height) < 0.25 * rest_height)
    # The bound was 120 and the old absolute-orientation transfer measured 91 on this take
    # (上半身). With the relative, rest-aligned transfer the same take reads 47.4 (首), and the
    # reference implementation's own frames give 75, so 90 is the line between "a person
    # leaning" and "a bone keyed in a frame it does not belong to".
    untangled = report["worst_body_deg"] < 90.0
    ok = bool(report["finite"] and upright and grounded and untangled)
    print(f"  applied in Blender: {report['bones']} bones, finite={report['finite']}, "
          f"head-above-hips={above} of {span:.3f}, hips={hips_height} (rest {rest_height}), "
          f"worst body bone {report['worst_bone'] or '-'} {report['worst_body_deg']} deg")
    print(f"  the pose is a body: upright={upright} grounded={grounded} "
          f"untangled={untangled} -> {'OK' if ok else 'FAIL'}")
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
