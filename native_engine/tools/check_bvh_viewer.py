"""Check the browser viewer's BVH kinematics against the reference parser.

Runs `web/bvh.js` under node on an exported file and compares every joint's world
position per frame with `mocap`-side parsing. The viewer has to agree with the
exporter exactly, or the browser would play a different motion than the file says.

usage: runtime/python.exe native_engine/tools/check_bvh_viewer.py [file.bvh]
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_mixamo_export_cpp import parse_bvh, world_positions  # noqa: E402

SCRIPT = """
const fs = require("fs");
const view = require(process.argv[2]);
const parsed = view.parseBvh(fs.readFileSync(process.argv[3], "utf8"));
const frames = parsed.frames.map((_, index) =>
  view.poseAt(parsed, index).map((matrix) => [matrix[3], matrix[7], matrix[11]]));
process.stdout.write(JSON.stringify({names: parsed.joints.map((joint) => joint.name), frames}));
"""


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        ROOT / "projects" / "_e2e_test" / "motion.bvh"
    if not target.is_file():
        print(f"  {target} is missing; run the pipeline first or pass a file")
        return 0
    viewer = ROOT / "web" / "bvh.js"
    work = Path(tempfile.mkdtemp(prefix="bvh_viewer_"))
    script = work / "dump.js"
    script.write_text(SCRIPT, encoding="utf-8")
    result = subprocess.run(["node", str(script), str(viewer), str(target)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("node failed: " + result.stderr)
    dumped = json.loads(result.stdout)

    parsed = parse_bvh(target)
    names = parsed[0]
    expected, _world = world_positions(parsed)
    got = np.asarray(dumped["frames"], dtype=np.float64)
    ok = dumped["names"] == list(names)
    error = float(np.abs(got - expected).max()) if got.shape == expected.shape else float("inf")
    print(f"  {target.name}: {len(names)} joints, {got.shape[0]} frames, "
          f"names {'match' if ok else 'DIFFER'}, position max|diff|={error:.3e}"
          f" -> {'OK' if ok and error <= 1e-9 else 'FAIL'}")
    print("OK" if ok and error <= 1e-9 else "FAIL")
    return 0 if ok and error <= 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main())
