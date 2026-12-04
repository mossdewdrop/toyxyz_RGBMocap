"""Check a rig descriptor written by `rig_import.py`.

The descriptor is the contract between the Blender importer and the C++ mapper,
so this verifies it stands on its own: hierarchy, buffer table, rest transforms,
inverse binds, skin and triangles. Nothing here needs Blender when a descriptor
already exists.

usage: check.cmd check_rig_import_cpp.py [--descriptor <folder>]
       check.cmd check_rig_import_cpp.py --source <character.fbx> [--blender <exe>]
"""
from __future__ import annotations

import os
import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data")) / "Anna"
SCRIPT = ROOT / "native_engine" / "tools" / "rig_import.py"


def blender_executable(explicit: str | None) -> Path | None:
    """The same rule the application uses, so a green run here means something elsewhere.

    This used to search only the environment and two folders under the tree, so a machine
    with Blender installed anywhere else reported "Blender is not configured" and skipped —
    which is a claim about the machine that this check is not in a position to make.
    """
    if explicit:
        path = Path(explicit)
        if path.is_dir():
            path = path / "blender.exe"
        return path if path.is_file() else None
    from blender_path import locate
    return locate(ROOT)


def import_rig(blender: Path, source: Path, out: Path) -> tuple[int, str]:
    arguments = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
                 "--python-exit-code", "1", "--python", str(SCRIPT), "--",
                 "--source", str(source), "--out", str(out)]
    result = subprocess.run(arguments, capture_output=True, text=True)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


class Blob:
    def __init__(self, descriptor: dict, path: Path) -> None:
        self.data = path.read_bytes()
        self.entries: dict[str, dict] = {}
        for entry in descriptor.get("buffers", []):
            self.entries[entry["name"]] = entry

    def read(self, name: str) -> np.ndarray | None:
        entry = self.entries.get(name)
        if entry is None:
            return None
        kind = "<f4" if entry["dtype"] == "f32" else "<i4"
        itemsize = 4
        start = entry["offset"]
        end = start + entry["count"] * itemsize
        if end > len(self.data):
            return None
        values = np.frombuffer(self.data[start:end], dtype=kind)
        return values.reshape(entry["shape"]) if entry["shape"] else values


def check_descriptor(descriptor_path: Path) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    blob = Blob(descriptor, descriptor_path.with_name("rig.bin"))

    results.append(("schema", descriptor.get("schema") == "rgbmocap.rig/1",
                    str(descriptor.get("schema"))))
    armatures = descriptor.get("armatures") or []
    meshes = descriptor.get("meshes") or []
    results.append(("one character armature", len(armatures) >= 1, f"{len(armatures)}"))
    if not armatures:
        return results

    bones = armatures[0]["bones"]
    names = [bone["name"] for bone in bones]
    parents = [bone["parent"] for bone in bones]
    roots = [number for number, parent in enumerate(parents) if parent < 0]
    results.append(("single root", len(roots) == 1 and roots[0] == 0,
                    f"roots={[names[number] for number in roots]}"))
    valid_parents = all(parent < number for number, parent in enumerate(parents))
    results.append(("parents precede children", valid_parents, ""))

    # Rest positions composed down the hierarchy must equal the rest buffer, which
    # is the invariant that catches a wrong parent, a dropped bone or a matrix that
    # was written in the wrong order.
    rest = blob.read("armature_0_rest")
    if rest is None:
        results.append(("rest buffer", False, "missing"))
        rest = np.zeros((len(bones), 3))
    composed = np.zeros((len(bones), 3))
    world_matrix = np.array(armatures[0]["matrix_world"], dtype=np.float64).reshape(4, 4)
    worst = 0.0
    for number, bone in enumerate(bones):
        # `rest_local` is parent-relative in armature space, so the chain is walked
        # from the bone up to its root and composed root-first; the armature's own
        # matrix (which carries the file's unit, e.g. 0.0254 for an FBX authored in
        # inches) is applied last.
        chain = []
        walk = number
        while walk >= 0:
            chain.append(walk)
            walk = parents[walk]
        matrix = np.eye(4)
        for index in reversed(chain):
            matrix = matrix @ np.array(bones[index]["rest_local"], dtype=np.float64).reshape(4, 4)
        matrix = world_matrix @ matrix
        composed[number] = matrix[:3, 3]
        worst = max(worst, float(np.abs(composed[number] - rest[number]).max()))
    results.append(("rest matches the local chain", worst <= 1e-5, f"max {worst:.2e} m"))
    units = armatures[0].get("source_units")
    results.append(("source units recorded", units not in (None, "unknown"),
                    f"{units} (armature scale {armatures[0].get('unit_scale')})"))

    ibm = blob.read("armature_0_inverse_bind")
    if ibm is None:
        results.append(("inverse bind", False, "missing"))
    else:
        worst = 0.0
        for number in range(len(bones)):
            world = np.eye(4)
            world[:3, 3] = rest[number]
            # The descriptor stores the inverse of the full world rest matrix; the
            # rotation part is not recoverable from `rest`, so check only the
            # translation relationship, which is what a wrong order breaks.
            inverse = np.array(ibm[number], dtype=np.float64).reshape(4, 4)
            worst = max(worst, float(np.abs(inverse[:3, :3] @ world[:3, 3] + inverse[:3, 3]).max()))
        results.append(("inverse bind is the inverse", worst <= 1e-4, f"max {worst:.2e}"))

    vertices = 0
    for number, mesh in enumerate(meshes):
        stem = "mesh_" + str(number)
        positions = blob.read(stem + "_positions")
        indices = blob.read(stem + "_indices")
        pairs = blob.read(stem + "_pairs")
        weights = blob.read(stem + "_weights")
        ok = (positions is not None and positions.shape == (mesh["vertices"], 3)
              and indices is not None and indices.shape[1] == 3
              and pairs is not None and weights is not None
              and pairs.shape == (mesh["weights"], 2)
              and weights.shape == (mesh["weights"],))
        results.append((f"{mesh['name']}: buffers", ok, f"{mesh['vertices']} vertices"))
        if not ok:
            continue
        vertices += mesh["vertices"]
        inside = bool((indices >= 0).all() and (indices < mesh["vertices"]).all())
        results.append((f"{mesh['name']}: triangles in range", inside, f"{len(indices)}"))
        if mesh["weights"]:
            skin_ok = (bool((pairs[:, 0] >= 0).all() and (pairs[:, 0] < mesh["vertices"]).all()
                            and (pairs[:, 1] >= 0).all() and (pairs[:, 1] < len(bones)).all())
                       and bool((weights > 0.0).all() and (weights <= 1.0 + 1e-6).all()))
            results.append((f"{mesh['name']}: skin indices and weights", skin_ok,
                            f"{mesh['weights']} entries"))
    results.append(("mesh vertices counted", vertices > 0, f"{vertices}"))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", help="folder or rig.json written by rig_import.py")
    parser.add_argument("--source", help="character FBX; imports with Blender first")
    parser.add_argument("--blender", help="blender executable or its folder")
    options = parser.parse_args()

    if not SCRIPT.is_file():
        print("  skipped: rig_import.py is missing")
        return 0

    with tempfile.TemporaryDirectory(prefix="rig-check-") as room:
        folder = Path(room)
        if options.descriptor:
            path = Path(options.descriptor)
            descriptor_path = path if path.is_file() else path / "rig.json"
            if not descriptor_path.is_file():
                print(f"  missing descriptor: {descriptor_path}")
                return 1
        else:
            # With no argument, read the local fixture: a descriptor validator that never
            # sees a descriptor validates nothing, and the fixture is what every other rig
            # check uses. Absent, it still skips cleanly.
            source = Path(options.source) if options.source else FIXTURE / "Anna - Regular.FBX"
            blender = blender_executable(options.blender)
            if blender is None:
                print("  skipped: Blender is not configured (set RGB_MOCAP_BLENDER)")
                return 0
            if not source.is_file():
                print(f"  skipped: no descriptor given and no fixture at {source}")
                return 0
            out = folder / "rig"
            code, text = import_rig(blender, source, out)
            if code != 0:
                print("  import failed:")
                print("   " + "\n   ".join(text.strip().splitlines()[-6:]))
                return 1
            descriptor_path = out / "rig.json"

            # The same file twice must produce the same bytes; a timestamp or a
            # set-ordered list would break this and make caches unusable.
            again = folder / "rig2"
            import_rig(blender, source, again)
            same = ((out / "rig.json").read_bytes() == (again / "rig.json").read_bytes()
                    and (out / "rig.bin").read_bytes() == (again / "rig.bin").read_bytes())
            print(f"  deterministic import: {'identical' if same else 'DIFFERS'} -> "
                  f"{'OK' if same else 'FAIL'}")
            if not same:
                return 1

        results = check_descriptor(descriptor_path)
    for label, ok, detail in results:
        print(f"  {label}: {detail} -> {'OK' if ok else 'FAIL'}")
    passed = all(ok for _, ok, _ in results)
    print("OK" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
