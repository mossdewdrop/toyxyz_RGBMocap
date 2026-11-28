"""Check that the export lands the take on the floor the correction was applied to.

Upstream aligns an applied automatic flat floor at export time (857af22), so a take
does not ship hovering or sunk. The check runs the export twice on a copy of the
recorded project — once as shipped, once with `--floor-align 0` — and asserts the
whole take moved by exactly the reported floor and nothing else changed. A report
without an automatic floor must not move at all.

usage: check.cmd check_export_floor_cpp.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
MODEL = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"


def load_check():
    spec = importlib.util.spec_from_file_location(
        "fc", ROOT / "native_engine" / "tools" / "check_fbx_export_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(fc, project: Path, out: Path, align: bool | None) -> tuple[np.ndarray, str]:
    arguments = [str(EXE), "--model", str(MODEL), "--prediction",
                 str(project / "flow_prediction.npz"), "--project", str(project),
                 "--out", str(out)]
    if align is False:
        arguments.extend(["--floor-align", "0"])
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("export_flow failed:\n" + (result.stderr or ""))
    joints, motion, count = fc.read_bvh(out)
    return fc.bvh_positions(joints, motion), result.stdout


def main() -> int:
    if not EXE.is_file() or not MODEL.is_file():
        print("  skipped: export_flow is not built or the body model is absent")
        return 0
    report = PROJECT / "corrected_initial_correction.json"
    if not report.is_file():
        print(f"  skipped: no correction report in {PROJECT}")
        return 0
    documented = json.loads(report.read_text(encoding="utf-8"))
    options = documented.get("options", {})
    if not (options.get("auto_floor") and options.get("foot_lock")
            and documented.get("mode") == "flat" and documented.get("segment_count")):
        print("  skipped: the recorded report has no applied automatic flat floor")
        return 0
    floor = float(documented["floor"])
    fc = load_check()

    room = Path(tempfile.mkdtemp(prefix="export-floor-"))
    ok = True
    try:
        project = room / "person_001"
        project.mkdir()
        shutil.copy2(PROJECT / "flow_prediction.npz", project / "flow_prediction.npz")
        shutil.copy2(report, project / "corrected_initial_correction.json")

        aligned, text = export(fc, project, room / "aligned.bvh", None)
        plain, _ = export(fc, project, room / "plain.bvh", False)
        shift = aligned[:, :, 1] - plain[:, :, 1]
        moved = float(np.abs(shift - (-floor)).max())
        follows = moved <= 1e-6
        ok &= follows
        print(f"  shift is the reported floor ({-floor:+.4f} m): "
              f"max|diff|={moved:.2e} m -> {'OK' if follows else 'FAIL'}")
        horizontal = float(np.abs(aligned[:, :, [0, 2]] - plain[:, :, [0, 2]]).max())
        untouched = horizontal <= 1e-9
        ok &= untouched
        print(f"  horizontal unchanged: max|diff|={horizontal:.2e} m -> "
              f"{'OK' if untouched else 'FAIL'}")
        reported = "floor-align" in text
        ok &= reported
        print(f"  the export says it shifted: {'yes' if reported else 'no'} -> "
              f"{'OK' if reported else 'FAIL'}")

        # A manual floor, or a correction that did not lock feet, must not move.
        manual = dict(documented)
        manual["options"] = dict(options, auto_floor=False, floor=0.0)
        (project / "corrected_initial_correction.json").write_text(
            json.dumps(manual), encoding="utf-8")
        manual_points, manual_text = export(fc, project, room / "manual.bvh", None)
        manual_shift = float(np.abs(manual_points[:, :, 1] - plain[:, :, 1]).max())
        stayed = manual_shift <= 1e-9 and "floor-align" not in manual_text
        ok &= stayed
        print(f"  a manual floor does not move the take: shift {manual_shift:.2e} m -> "
              f"{'OK' if stayed else 'FAIL'}")
    finally:
        shutil.rmtree(room, ignore_errors=True)

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
