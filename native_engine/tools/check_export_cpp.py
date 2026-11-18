"""Check the exported BVH variants: Biped conversion and the leading rest pose.

Exports one take through the normal chain, then converts the generic BVH both
with the C++ converter and with the Python reference. The two files have to agree
byte for byte: the converter is a pure text transform of the same hierarchy. The
T-pose option has to add exactly one zero-rotation frame in front, leaving the
motion frames untouched.

usage: check.cmd check_export_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_correct_flow_cpp import synthetic_prediction  # noqa: E402

EXPORT = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
PROBE = ROOT / "native_engine" / "build_gpu" / "Release" / "biped_probe.exe"


def export(model: Path, work: Path, out: Path, profile: str | None,
           tpose: bool = False, origin: bool = False, symmetric: bool = False) -> None:
    arguments = [str(EXPORT), "--model", str(model), "--prediction",
                 str(work / "flow_prediction.npz"), "--out", str(out)]
    if profile:
        arguments += ["--profile", profile]
    if tpose:
        arguments += ["--tpose", "1"]
    if origin:
        arguments += ["--origin", "1"]
    if symmetric:
        arguments += ["--symmetric", "1"]
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"export_flow failed: {result.stderr}")


def reference(generic: Path, out: Path) -> None:
    from mocap.biped_bvh import convert

    with generic.open("rb") as source, out.open("wb") as target:
        convert(source, target)


def motion_rows(path: Path) -> tuple[int, list[list[str]]]:
    """The frame count and every motion row, split into fields."""
    lines = path.read_text(encoding="utf-8").splitlines()
    motion = lines.index("MOTION")
    count = int(lines[motion + 1].split(":")[1])
    return count, [lines[motion + 3 + index].split() for index in range(count)]


def compare(name: str, actual: Path, expected: Path) -> bool:
    left = actual.read_bytes()
    right = expected.read_bytes()
    if left == right:
        print(f"  {name}: {len(left)} bytes identical -> OK")
        return True
    # Report where they diverge so a numeric drift is distinguishable from a
    # structural one.
    line = 0
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            line = left[:index].count(b"\n") + 1
            break
    worst = 0.0
    for first, second in zip(left.split(b"\n"), right.split(b"\n")):
        one, two = first.split(), second.split()
        if len(one) != len(two):
            worst = float("inf")
            break
        for token in range(len(one)):
            try:
                worst = max(worst, abs(float(one[token]) - float(two[token])))
            except ValueError:
                if one[token] != two[token]:
                    worst = float("inf")
    print(f"  {name}: differs at line {line} (max value delta {worst}) -> FAIL")
    return False


def main() -> int:
    from mocap.models import BY_KEY

    model = Path(BY_KEY["smplh"].path)
    work = Path(tempfile.mkdtemp(prefix="biped_"))
    rng = np.random.default_rng(4127)
    np.savez(work / "flow_prediction.npz", **synthetic_prediction(rng, 16))

    generic = work / "generic.bvh"
    export(model, work, generic, None)
    text = generic.read_text(encoding="utf-8")
    ok = ["HIERARCHY" in text and "JOINT" in text]
    print(f"  generic export: lines={len(text.splitlines())} -> "
          f"{'OK' if ok[0] else 'FAIL'}")

    cpp = work / "cpp_biped.bvh"
    result = subprocess.run([str(PROBE), str(generic), str(cpp)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"biped_probe failed: {result.stderr}")
    py = work / "py_biped.bvh"
    reference(generic, py)
    converted = compare("converter", cpp, py)
    ok.append(converted)

    # The stage's own `--profile biped` has to deliver the same file.
    direct = work / "direct_biped.bvh"
    export(model, work, direct, "biped")
    same = direct.read_bytes() == cpp.read_bytes()
    ok.append(same)
    print(f"  --profile biped matches: {same} -> {'OK' if same else 'FAIL'}")

    # Character Studio names and one uniform channel triple.
    hierarchy = cpp.read_text(encoding="utf-8")
    named = (hierarchy.count("Finger") > 0 and "Chest2" in hierarchy
             and "Zrotation Xrotation Yrotation" in hierarchy
             and not (work / "direct_biped.bvh.generic").exists())
    ok.append(named)
    print(f"  biped names: fingers={'Finger' in hierarchy} chest2={'Chest2' in hierarchy} "
          f"-> {'OK' if named else 'FAIL'}")

    # A source skeleton the converter does not know must be refused, not guessed.
    broken = work / "broken.bvh"
    broken.write_text(hierarchy.replace("JOINT Chest", "JOINT Torso", 1), encoding="utf-8")
    rejected = subprocess.run([str(PROBE), str(broken), str(work / "never.bvh")],
                              capture_output=True, text=True)
    refused = rejected.returncode != 0 and "Unsupported Biped bone" in rejected.stderr
    ok.append(refused)
    print(f"  unknown bone: rc={rejected.returncode} -> {'OK' if refused else 'FAIL'}")

    # The rest pose: one extra frame in front, no rotation, the same root.
    posed = work / "tpose.bvh"
    export(model, work, posed, None, tpose=True)
    counted, generic_rows = motion_rows(generic)
    posed_count, posed_rows = motion_rows(posed)
    posed_ok = (posed_count == counted + 1
                and posed_rows[0][:3] == generic_rows[0][:3]
                and all(abs(float(value)) < 1e-9 for value in posed_rows[0][3:])
                and posed_rows[1:] == generic_rows)
    ok.append(posed_ok)
    print(f"  t-pose lead-in: frames={posed_count}/{counted} "
          f"rest={posed_rows[0][:3]} -> {'OK' if posed_ok else 'FAIL'}")

    # Placing at the origin moves the take without changing its motion.
    centred = work / "origin.bvh"
    export(model, work, centred, None, origin=True)
    centred_count, centred_rows = motion_rows(centred)
    first = [float(value) for value in centred_rows[0][:3]]
    plain_first = [float(value) for value in generic_rows[0][:3]]
    deltas_ok = all(
        abs((float(centred_rows[index + 1][axis]) - float(centred_rows[index][axis])) -
            (float(generic_rows[index + 1][axis]) - float(generic_rows[index][axis]))) < 1e-6
        for index in range(len(generic_rows) - 1) for axis in range(3))
    origin_ok = (centred_count == counted and abs(first[0]) < 1e-6 and abs(first[2]) < 1e-6
                 and abs(first[1] - plain_first[1]) < 1e-6 and deltas_ok)
    ok.append(origin_ok)
    print(f"  place at origin: frames={centred_count} first={[round(v, 6) for v in first]} "
          f"delta_preserved={deltas_ok} -> {'OK' if origin_ok else 'FAIL'}")

    # The symmetric rest pose has to match mocap/export_options.symmetric_rest.
    symmetric = work / "symmetric.bvh"
    export(model, work, symmetric, None, symmetric=True)
    from mocap.export_options import read_header  # noqa: PLC0415

    import io  # noqa: PLC0415

    expected_lines, _ = read_header(io.BytesIO(generic.read_bytes()), symmetric=True)
    expected = [tuple(float(value) for value in line.split()[1:4])
                for line in expected_lines if b"OFFSET" in line]
    produced = [tuple(float(value) for value in line.split()[1:4])
                for line in symmetric.read_bytes().splitlines() if b"OFFSET" in line]
    offsets_match = (len(expected) == len(produced)
                     and all(abs(a - b) <= 2e-9
                             for want, got in zip(expected, produced)
                             for a, b in zip(want, got)))
    frames_match = motion_rows(symmetric)[1] == generic_rows
    ok.append(offsets_match and frames_match)
    print(f"  symmetric rest: offsets={len(produced)}/{len(expected)} "
          f"match={offsets_match} frames_kept={frames_match} -> "
          f"{'OK' if offsets_match and frames_match else 'FAIL'}")

    # Biped keeps the extra frame and keeps its rotations at zero too.
    posed_biped = work / "tpose_biped.bvh"
    export(model, work, posed_biped, "biped", tpose=True)
    biped_count, biped_rows = motion_rows(posed_biped)
    biped_ok = (biped_count == counted + 1
                and all(abs(float(value)) < 1e-9 for value in biped_rows[0][3:]))
    ok.append(biped_ok)
    print(f"  t-pose with biped: frames={biped_count} -> "
          f"{'OK' if biped_ok else 'FAIL'}")

    bad_profile = subprocess.run([str(EXPORT), "--model", str(model), "--prediction",
                                  str(work / "flow_prediction.npz"), "--out",
                                  str(work / "never.bvh"), "--profile", "banana"],
                                 capture_output=True, text=True)
    profile_ok = bad_profile.returncode != 0
    ok.append(profile_ok)
    print(f"  unknown profile: rc={bad_profile.returncode} -> "
          f"{'OK' if profile_ok else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
