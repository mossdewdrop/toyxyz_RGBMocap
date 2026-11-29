"""The page's BVH reader against the reference parser.

`web/bvh.js` is what turns a delivered take into the motion the viewport draws. If it composed
offsets or channel orders differently from the exporter, the browser would play a motion the file
does not contain — and every screenshot would still look plausible, which is why nothing else
catches it. The only check that compared the two (`check_bvh_viewer.py`) belongs to the Python
tree: `check.cmd` never runs it, and its default fixture is a project this tree does not keep.

So this one builds the file it needs, in the exporter's own shapes: a root with the three
position channels before its rotations, a child on the standard order, and a grandchild that
declares another order — an implementation that assumes one order for every joint cannot agree
with the reference on the last one. Positions are compared per frame and per joint; the reference
parser is the same one `check_mixamo_export_cpp.py` holds the C++ writer to.

`node` is the only dependency, and it is not shipped with the application: without it the check
skips cleanly, as the conventions allow.

usage: check.cmd check_bvh_viewer_cpp.py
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_mixamo_export_cpp import parse_bvh, world_positions  # noqa: E402

VIEWER = ROOT / "web" / "bvh.js"

SCRIPT = """
const fs = require("fs");
const view = require(process.argv[2]);
const parsed = view.parseBvh(fs.readFileSync(process.argv[3], "utf8"));
const frames = parsed.frames.map((_, index) =>
  view.poseAt(parsed, index).map((matrix) => view.position(matrix)));
process.stdout.write(JSON.stringify({
  names: parsed.joints.map((joint) => joint.name),
  frames,
}));
"""


def take_text() -> str:
    return (
        "HIERARCHY\n"
        "ROOT hip\n"
        "{\n"
        "  OFFSET 0.000000 1.000000 0.000000\n"
        "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
        "  JOINT spine\n"
        "  {\n"
        "    OFFSET 0.000000 0.200000 0.000000\n"
        "    CHANNELS 3 Zrotation Xrotation Yrotation\n"
        "    JOINT head\n"
        "    {\n"
        "      OFFSET 0.000000 0.300000 0.100000\n"
        "      CHANNELS 3 Xrotation Zrotation Yrotation\n"
        "      End Site\n"
        "      {\n"
        "        OFFSET 0.000000 0.150000 0.000000\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
        "MOTION\n"
        "Frames: 3\n"
        "Frame Time: 0.033333\n"
        "0.0 1.0 0.0 0.0 0.0 0.0  10.0 -20.0 30.0  5.0 -15.0 25.0\n"
        "0.1 1.1 0.2 30.0 -10.0 45.0  -40.0 15.0 60.0  -25.0 35.0 -5.0\n"
        "0.2 1.2 0.4 -60.0 20.0 -90.0  70.0 -50.0 120.0  80.0 -60.0 15.0\n"
    )


def main() -> int:
    if not VIEWER.is_file():
        print(f"  skipped: the page has no {VIEWER.name}")
        return 0
    node = shutil.which("node")
    if node is None:
        print("  skipped: node is not installed")
        return 0
    work = Path(tempfile.mkdtemp(prefix="bvh_viewer_"))
    try:
        take = work / "take.bvh"
        take.write_text(take_text(), encoding="utf-8")
        script = work / "dump.js"
        script.write_text(SCRIPT, encoding="utf-8")
        done = subprocess.run([node, str(script), str(VIEWER), str(take)],
                              capture_output=True, text=True, timeout=120)
        if done.returncode != 0:
            print("  node failed: " + (done.stderr or done.stdout or "").strip()[:400])
            print("FAIL")
            return 1
        dumped = json.loads(done.stdout)
        parsed = parse_bvh(take)
        names = parsed[0]
        expected, _world = world_positions(parsed)
        got = np.asarray(dumped["frames"], dtype=np.float64)
        named = dumped["names"] == list(names)
        error = (float(np.abs(got - expected).max())
                 if got.shape == expected.shape else float("inf"))
        ok = named and error <= 1e-9
        print(f"  {len(names)} joints x {got.shape[0] if got.ndim == 3 else 0} frames: names "
              f"{'match' if named else 'DIFFER'}, position max|diff|={error:.3e} -> "
              f"{'OK' if ok else 'FAIL'}")
        print("OK" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
