"""Parity check for the C++ numpy artifact layer.

`native_engine/src/artifacts.cpp` must read every archive the pipeline writes
(including deflated members) and write archives numpy reads back. This compares
member names, dtypes, shapes and value summaries, then round-trips each file
through the C++ writer and checks numpy sees the same bytes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "check_artifacts.exe"
DEFAULT = ROOT / "projects" / "_native_sam_test" / "person_001"
NAMES = ("tracking.npz", "flow_camera.npz", "flow_tokens.npz", "flow_prediction.npz",
         "flow_hamer_hands.npz", "hmr4d_results.npz", "corrected_initial.npz")
DTYPES = {"float32": "f4", "float64": "f8", "int64": "i8", "int32": "i4", "int16": "i2",
          "uint8": "u1", "bool": "b1"}


def run(args):
    result = subprocess.run([str(EXE), *map(str, args)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("check_artifacts failed:\n" + result.stdout + result.stderr)
    return result.stdout


def main() -> int:
    import numpy as np

    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    paths = [folder / name for name in NAMES if (folder / name).is_file()]
    if not paths:
        raise SystemExit("no artifacts found in " + str(folder))
    failures = 0
    report = [json.loads(line) for line in run(paths).splitlines() if line.strip()]
    for entry in report:
        path = Path(entry["path"])
        with np.load(path) as data:
            expected = {key: data[key] for key in data.files}
        seen = {item["name"] for item in entry["arrays"]}
        if seen != set(expected):
            print(f"{path.name}: members differ: {sorted(seen)} vs {sorted(expected)}")
            failures += 1
            continue
        worst = 0.0
        for item in entry["arrays"]:
            array = expected[item["name"]]
            if array.dtype.kind == "U":
                if item.get("text") != str(array.item()):
                    print(f"{path.name}:{item['name']}: text {item.get('text')!r} vs {str(array.item())!r}")
                    failures += 1
                continue
            if array.dtype.kind not in "fiub":
                continue
            if item["dtype"] != {"f4": "float32", "f8": "float64", "i8": "int64",
                                 "i4": "int32", "i2": "int16", "u1": "uint8",
                                 "b1": "bool"}.get(array.dtype.str[1:], "?"):
                print(f"{path.name}:{item['name']}: dtype {item['dtype']} vs {array.dtype}")
                failures += 1
            if list(item["shape"]) != list(array.shape):
                print(f"{path.name}:{item['name']}: shape {item['shape']} vs {array.shape}")
                failures += 1
            values = array.astype(np.float64)
            for key, ours in (("sum", float(values.sum())), ("min", float(values.min())),
                              ("max", float(values.max()))):
                scale = max(1.0, abs(ours))
                delta = abs(item[key] - ours) / scale
                worst = max(worst, delta)
                if delta > 1e-6:
                    print(f"{path.name}:{item['name']}: {key} {item[key]!r} vs {ours!r}")
                    failures += 1
        print(f"{path.name}: {len(entry['arrays'])} members, worst relative delta {worst:.2e}")

        # Round trip through the C++ writer and read it back with numpy.
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / path.name
            run(["--write", path, target])
            with np.load(target) as copy:
                for key in expected:
                    if not np.array_equal(copy[key], expected[key]):
                        print(f"{path.name}:{key}: round trip changed values")
                        failures += 1
        print(f"{path.name}: round trip ok")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
