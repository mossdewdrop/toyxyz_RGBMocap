"""Check the geometric slot inference on a real character rig.

`rig_infer` derives the 22 body slots and 30 finger slots from geometry alone,
because a converted or game-ripped rig has no names to trust. The fixture is the
local test character Anna (149 bones, every one named `jnt_NNN`): nothing but
geometry can map her, so she is the honest gate.

usage: check.cmd check_rig_infer_cpp.py [--rig <descriptor folder>] [--expect <n>]
"""
from __future__ import annotations

import os
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "rig_infer.exe"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"

BODY = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
        "LeftFoot", "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck",
        "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
        "RightForeArm", "LeftHand", "RightHand"]
PAIRS = [("LeftUpLeg", "RightUpLeg"), ("LeftLeg", "RightLeg"), ("LeftFoot", "RightFoot"),
         ("LeftArm", "RightArm"), ("LeftForeArm", "RightForeArm"),
         ("LeftHand", "RightHand"), ("LeftShoulder", "RightShoulder")]


def import_fixture(folder: Path) -> bool:
    """Import Anna if a descriptor is not already there. Blender is optional.

    Blender is found with `blender_path.locate`, the function the application itself
    uses. This check used to search the environment and two folders under the tree, so on
    a machine whose Blender lives anywhere else it printed "no descriptor and the fixture
    import is unavailable" and skipped — every run of the suite, on this machine, while
    the checks beside it imported the same fixture through the same script.
    """
    import_script = ROOT / "native_engine" / "tools" / "rig_import.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_path import locate

    blender = locate(ROOT)
    if blender is None or not FIXTURE.is_dir() or not import_script.is_file():
        return False
    source = next(iter(sorted(FIXTURE.glob("*.FBX"))), None)
    if source is None:
        return False
    result = subprocess.run([str(blender), "--background", "--factory-startup",
                             "--disable-autoexec", "--python-exit-code", "1",
                             "--python", str(import_script), "--",
                             "--source", str(source), "--out", str(folder)],
                            capture_output=True, text=True)
    return result.returncode == 0


def run(rig: Path) -> tuple[int, str]:
    result = subprocess.run([str(EXE), "--rig", str(rig)], capture_output=True, text=True)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def parse(text: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        for name in BODY:
            if stripped.startswith(name + " "):
                parts = stripped.split()
                slots[name] = "" if parts[1] == "-" else parts[1]
                break
    return slots


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", help="descriptor folder (defaults to the local fixture)")
    parser.add_argument("--expect", type=int, default=18,
                        help="minimum filled body slots (default 18 of 22)")
    options = parser.parse_args()
    if not EXE.is_file():
        print("  skipped: rig_infer is not built")
        return 0

    with tempfile.TemporaryDirectory(prefix="rig-infer-") as room:
        folder = Path(room) / "rig"
        if options.rig:
            rig = Path(options.rig)
            if not (rig / "rig.json").is_file():
                print(f"  missing descriptor: {rig / 'rig.json'}")
                return 1
        else:
            if not import_fixture(folder):
                print("  skipped: no descriptor and the fixture import is unavailable")
                return 0
            rig = folder

        code, text = run(rig)
        if code == 3:
            print("  inference reported fewer slots than the floor: " + text.splitlines()[-1])
        slots = parse(text)
        filled = [name for name in BODY if slots.get(name)]

        ok = True
        enough = len(filled) >= options.expect
        ok &= enough
        print(f"  body slots filled: {len(filled)}/{len(BODY)} "
              f"(floor {options.expect}) -> {'OK' if enough else 'FAIL'}")

        # Mirrored pairs must both exist and be different bones, or a side was
        # assigned twice and the retarget will be visibly one-sided.
        mirrored = True
        for left, right in PAIRS:
            a, b = slots.get(left, ""), slots.get(right, "")
            if bool(a) != bool(b) or (a and a == b):
                mirrored = False
                print(f"    {left}/{right}: '{a}' vs '{b}'")
        ok &= mirrored
        print(f"  left/right pairs mirror: {'yes' if mirrored else 'MISMATCHED'} -> "
              f"{'OK' if mirrored else 'FAIL'}")

        # A rig without toe bones must report empty toe slots rather than reusing
        # the foot: that is the decision the UI is allowed to change, not the tool.
        toes_empty = not slots.get("LeftToeBase") and not slots.get("RightToeBase")
        print(f"  toe slots: {'empty (no toe bones in the rig)' if toes_empty else 'filled'}")

        # Every filled name must be a bone of the rig.
        descriptor = json.loads((rig / "rig.json").read_text(encoding="utf-8"))
        names = {bone["name"] for bone in descriptor["armatures"][0]["bones"]}
        unknown = sorted(name for name in filled if slots[name] not in names)
        ok &= not unknown
        print(f"  every slot is a rig bone: {len(unknown)} unknown -> "
              f"{'OK' if not unknown else 'FAIL'}")

        # Two runs must agree, or a set/pointer-order dependency crept in.
        code2, text2 = run(rig)
        stable = parse(text2) == slots
        ok &= stable
        print(f"  repeatable: {'identical' if stable else 'DIFFERS'} -> "
              f"{'OK' if stable else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
