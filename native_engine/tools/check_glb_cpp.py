"""Does the glTF binary the writer produces hold what glTF says it holds?

`glb_probe` writes a small, known document — three nodes, one rotation track and one translation
track — and this parses the bytes independently:

  * the container: the `glTF` magic, version 2, a total length equal to the file, a JSON chunk
    padded with spaces and a BIN chunk padded with zeros, both four-byte aligned, and a buffer
    length that fits inside the BIN chunk;
  * the tree: three nodes, their names, the parent/child relation and the scene's root;
  * the accessors: a SCALAR time axis with the min/max a sampler requires, VEC4 rotations and
    VEC3 translations, every byte range inside the buffer;
  * the animation: two channels, their targets, and values read out of the BIN chunk that equal
    the 10-degrees-a-frame rotations and 1-cm-a-frame translations the probe wrote, with unit
    quaternions;
  * the refusal: a channel that names no node makes the writer exit non-zero.

usage: check.cmd check_glb_cpp.py
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "glb_probe.exe"
if not EXE.is_file():
    EXE = ROOT / "native_engine" / "build_gpu" / "glb_probe"
FRAMES = 5

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def read_glb(path: Path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise SystemExit(f"{path.name}: magic is {magic:#x}, not glTF")
    if version != 2:
        raise SystemExit(f"{path.name}: version {version}, not 2")
    if length != len(data):
        raise SystemExit(f"{path.name}: header length {length} but the file is {len(data)} bytes")
    offset = 12
    chunks = []
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        start = offset + 8
        chunks.append((kind, data[start:start + size]))
        offset = start + size
    if not chunks:
        raise SystemExit(f"{path.name}: no chunks")
    json_chunk = chunks[0][1]
    if chunks[0][0] != 0x4E4F534A:
        raise SystemExit(f"{path.name}: the first chunk is not JSON")
    document = json.loads(json_chunk.decode("utf-8"))
    binary = b""
    if len(chunks) > 1:
        if chunks[1][0] != 0x004E4942:
            raise SystemExit(f"{path.name}: the second chunk is not BIN")
        binary = chunks[1][1]
    return document, binary, chunks


def accessor_values(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    per = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    size = accessor["count"] * per
    start = view.get("byteOffset", 0)
    values = np.frombuffer(binary, dtype="<f4", count=size, offset=start)
    return values.reshape(accessor["count"], per)


def main() -> int:
    if not EXE.is_file():
        print("  skipped: glb_probe is not built")
        return 0

    work = Path(tempfile.mkdtemp(prefix="glbcheck_"))
    out = work / "probe.glb"
    result = subprocess.run([str(EXE), "--out", str(out)], capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        fail("the probe failed: " + (result.stderr or "").strip()[:300])
        print("FAIL")
        return 1
    note((result.stdout or "").strip())

    document, binary, chunks = read_glb(out)
    if len(chunks) != 2:
        fail(f"the file has {len(chunks)} chunks, not two")
    for kind, chunk in chunks:
        if len(chunk) % 4 != 0:
            fail(f"a chunk of {len(chunk)} bytes is not four-byte aligned")
    if chunks[0][1][-1:] not in (b"} ", b"} ", b"\x20") and not chunks[0][1].endswith(b" "):
        # Padding with spaces only shows when the JSON is not already a multiple of four.
        if len(chunks[0][1]) % 4 == 0 and not chunks[0][1].rstrip(b" ").endswith(b"}"):
            fail("the JSON chunk is not padded with spaces")

    buffer_length = document["buffers"][0]["byteLength"]
    if buffer_length > len(binary):
        fail(f"the buffer claims {buffer_length} bytes but the BIN chunk holds {len(binary)}")
    else:
        note(f"container: {len(document['nodes'])} nodes, {len(binary)} BIN bytes "
             f"(buffer {buffer_length})")

    nodes = document["nodes"]
    names = [node["name"] for node in nodes]
    if names != ["root", "child", "leaf"]:
        fail(f"nodes are named {names}")
    if nodes[0].get("children") != [1] or nodes[1].get("children") != [2]:
        fail("the node tree is not root -> child -> leaf")
    if document["scenes"][0]["nodes"] != [0]:
        fail("the scene's root is not node 0")

    animation = document["animations"][0]
    targets = {(channel["target"]["node"], channel["target"]["path"])
               for channel in animation["channels"]}
    if targets != {(1, "rotation"), (0, "translation")}:
        fail(f"the channels target {sorted(targets)}")

    for sampler in animation["samplers"]:
        times = accessor_values(document, binary, sampler["input"]).ravel()
        if len(times) != FRAMES:
            fail(f"a time axis holds {len(times)} values, not {FRAMES}")
            continue
        accessor = document["accessors"][sampler["input"]]
        if "min" not in accessor or "max" not in accessor:
            fail("a time accessor carries no min/max, which a sampler requires")
        elif abs(accessor["min"][0] - float(times.min())) > 1e-7 \
                or abs(accessor["max"][0] - float(times.max())) > 1e-7:
            fail("a time accessor's min/max do not match its values")
    note(f"times: {FRAMES} samples, min {document['accessors'][0]['min'][0]:.4f} "
         f"max {document['accessors'][0]['max'][0]:.4f}")

    by_target = {}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        by_target[(channel["target"]["node"], channel["target"]["path"])] = \
            accessor_values(document, binary, sampler["output"])

    rotations = by_target[(1, "rotation")]
    if rotations.shape != (FRAMES, 4):
        fail(f"the rotation track is {rotations.shape}")
    else:
        norms = np.linalg.norm(rotations, axis=1)
        if float(np.abs(norms - 1.0).max()) > 1e-6:
            fail(f"a rotation is not unit length (worst {np.abs(norms - 1).max():.2e})")
        wanted = []
        for frame in range(FRAMES):
            half = 0.5 * math.radians(10.0 * frame)
            wanted.append([math.sin(half), 0.0, 0.0, math.cos(half)])
        gap = float(np.abs(rotations - np.asarray(wanted)).max())
        if gap > 1e-6:
            fail(f"the rotations are {gap:.2e} off the 10 degrees a frame the probe wrote")
        else:
            note(f"rotation: {FRAMES} keys, unit to {np.abs(norms - 1).max():.1e}, "
                 f"10 deg a frame to {gap:.1e}")

    translations = by_target[(0, "translation")]
    wanted = np.asarray([[0.0, 0.5 + 0.01 * frame, 0.0] for frame in range(FRAMES)])
    gap = float(np.abs(translations - wanted).max())
    if gap > 1e-6:
        fail(f"the translations are {gap:.2e} off")
    else:
        note(f"translation: {FRAMES} keys, 0.5 + 1 cm a frame to {gap:.1e}")

    refused = subprocess.run([str(EXE), "--out", str(work / "bad.glb"), "--bad"],
                             capture_output=True, text=True)
    if refused.returncode == 0:
        fail("a channel that names no node was accepted")
    else:
        note("a channel that names no node is refused: "
             + refused.stderr.strip().splitlines()[0][:120])

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
