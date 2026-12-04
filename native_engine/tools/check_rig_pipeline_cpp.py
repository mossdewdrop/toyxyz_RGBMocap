"""Check the import -> infer chain as the application runs it.

`rig_import` starts Blender, validates what the script wrote and publishes the
descriptor atomically; `rig_infer` reads that descriptor and fills the slots. This
drives both on the local fixture (Anna: 149 anonymous bones) and checks the counts
the rest of the character path depends on.

usage: check.cmd check_rig_pipeline_cpp.py
"""
from __future__ import annotations

import os
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "native_engine" / "build_gpu" / "Release"
IMPORT = RELEASE / "rig_import.exe"
INFER = RELEASE / "rig_infer.exe"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"


def blender_executable() -> Path | None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_path import locate
    return locate(ROOT)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="keep the imported folder")
    options = parser.parse_args()
    if not IMPORT.is_file() or not INFER.is_file():
        print("  skipped: rig_import / rig_infer are not built")
        return 0
    if not SCRIPT.is_file():
        print("  skipped: rig_import.py is missing")
        return 0
    if not FIXTURE.is_dir():
        print("  skipped: the local fixture is absent")
        return 0
    blender = blender_executable()
    if blender is None:
        print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
        return 0
    # The fixture carries two costumes; the regular one is the measured basis
    # (149 bones / 10 meshes / 17,537 vertices). ArmorBreak is a smaller mesh set.
    source = FIXTURE / "Anna - Regular.FBX"
    if not source.is_file():
        source = next(iter(sorted(FIXTURE.glob("*.FBX"))), None)
    if source is None:
        print("  skipped: the fixture has no FBX")
        return 0

    room = Path(tempfile.mkdtemp(prefix="rig-pipeline-"))
    ok = True
    try:
        folder = room / "character"
        result = subprocess.run([str(IMPORT), "--source", str(source), "--out", str(folder),
                                 "--script", str(SCRIPT), "--blender", str(blender)],
                                capture_output=True, text=True)
        text = (result.stdout or "") + (result.stderr or "")
        match = re.search(r"bones=(\d+) meshes=(\d+) vertices=(\d+) weights=(\d+) "
                          r"height=([0-9.]+) units=(\S+)", text)
        imported = result.returncode == 0 and match is not None
        ok &= imported
        print(f"  import stage: {'ok' if imported else 'FAILED'} "
              f"{match.group(0) if match else text.strip().splitlines()[-1:] }")

        published = imported and (folder / "rig.json").is_file() and (folder / "rig.bin").is_file()
        stale = (room / "character.partial").exists()
        ok &= published and not stale
        print(f"  published atomically: {'yes' if published and not stale else 'no'} -> "
              f"{'OK' if published and not stale else 'FAIL'}")

        if published:
            bones = int(match.group(1))
            meshes = int(match.group(2))
            vertices = int(match.group(3))
            regular = source.name == "Anna - Regular.FBX"
            same = ((bones == 149 and meshes == 10 and vertices == 17537) if regular
                    else bones > 100)
            ok &= same
            print(f"  fixture counts for {source.name}: "
                  f"{'match' if same else 'DIFFER'} -> {'OK' if same else 'FAIL'}")

            inferred = subprocess.run([str(INFER), "--rig", str(folder)], capture_output=True,
                                      text=True)
            slots = re.search(r"body: (\d+)/(\d+) slots", inferred.stdout or "")
            filled = int(slots.group(1)) if slots else 0
            enough = inferred.returncode == 0 and filled >= 18
            ok &= enough
            print(f"  inference on the imported rig: {filled}/22 slots -> "
                  f"{'OK' if enough else 'FAIL'}")
    finally:
        if options.keep:
            print(f"  kept {room}")
        else:
            shutil.rmtree(room, ignore_errors=True)

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
