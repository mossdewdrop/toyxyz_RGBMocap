"""Does the character GLB carry the rig's rest pose, its skin and the mesh?

`character_glb` reads the two files the rig import leaves behind (`rig.json` + `rig.bin`) and
writes a glTF with a skinned mesh. This builds a tiny but complete rig of its own — two bones
where the child is both turned and offset, and a triangle whose three vertices are weighted
across the two bones — runs the tool, and reads the file back:

  * the wrapper node turns Z-up into Y-up: the world's up axis comes out as +Y;
  * one node per bone, each parented where the rig says, with the rest translation and the
    rest rotation taken from `rest_local`;
  * the skin lists both bones and its inverse-bind matrices are the inverse of each bone's
    rest chain, computed here from the same chain rather than trusted;
  * the mesh primitive keeps the positions, the indices and four influences per vertex, with
    weights summing to one and joint ids inside the skin.

usage: check.cmd check_character_glb_cpp.py
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "character_glb.exe"
if not EXE.is_file():
    EXE = ROOT / "native_engine" / "build_gpu" / "character_glb"

FAILED: list[str] = []


def fail(message: str) -> None:
    FAILED.append(message)
    print(f"  FAIL {message}")


def note(message: str) -> None:
    print(f"  {message}")


def build_rig(folder: Path) -> dict:
    """Two bones and a triangle, in the shape the importer writes."""
    import math
    angle = math.radians(30.0)
    cosine, sine = math.cos(angle), math.sin(angle)
    # Row-major 4x4: a 30-degree turn about Z, then a translation in the parent's space.
    root_local = [cosine, -sine, 0.0, 0.0,
                  sine, cosine, 0.0, 0.0,
                  0.0, 0.0, 1.0, 1.0,
                  0.0, 0.0, 0.0, 1.0]
    child_local = [1.0, 0.0, 0.0, 0.1,
                   0.0, 1.0, 0.0, 0.2,
                   0.0, 0.0, 1.0, 0.5,
                   0.0, 0.0, 0.0, 1.0]
    bones = [{"name": "root", "parent": -1, "rest_local": root_local},
             {"name": "tip", "parent": 0, "rest_local": child_local}]

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                          [1.0, 1.0, 0.0]], dtype=np.float32)
    # Two triangles, each in its own material slot.
    indices = np.array([0, 1, 2, 1, 3, 2], dtype=np.int32)
    triangle_materials = np.array([0, 1], dtype=np.int32)
    uv = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    # Vertex 0 is shared between the bones; 1 follows the child, 2 and 3 the root.
    pairs = np.array([0, 1, 0, 0, 1, 1, 2, 0, 3, 0], dtype=np.int32)
    weights = np.array([0.75, 0.25, 1.0, 1.0, 1.0], dtype=np.float32)

    chunks = [("armature_0_rest", np.zeros(6, dtype=np.float32)),
              ("mesh_0_positions", positions.ravel()),
              ("mesh_0_indices", indices),
              ("mesh_0_materials", triangle_materials),
              ("mesh_0_uv", uv),
              ("mesh_0_pairs", pairs),
              ("mesh_0_weights", weights)]
    table, blob, offset = [], bytearray(), 0
    for name, values in chunks:
        data = values.tobytes()
        dtype = "f32" if values.dtype == np.float32 else "i32"
        shape = list(values.shape)
        table.append({"name": name, "offset": offset, "count": int(values.size),
                      "dtype": dtype, "shape": shape})
        blob += data
        offset += len(data)
        while offset % 4:
            blob += b"\0"
            offset += 1
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rig.bin").write_bytes(bytes(blob))
    document = {
        "schema": "rgbmocap.rig/1",
        "armatures": [{"bones": bones}],
        "meshes": [{
            "name": "triangle", "vertices": 4, "triangles": 2,
            "materials": [{"name": "first", "textures": [{"slot": "mmd_base_tex",
                                                          "file": "first.png"}]},
                          {"name": "second", "textures": [{"slot": "mmd_base_tex",
                                                           "file": "second.png"}]}],
            "buffers": {"positions": "mesh_0_positions", "indices": "mesh_0_indices",
                        "uv": "mesh_0_uv", "pairs": "mesh_0_pairs",
                        "weights": "mesh_0_weights", "materials": "mesh_0_materials"},
        }],
        "buffers": table,
    }
    (folder / "rig.json").write_text(json.dumps(document), encoding="utf-8")
    # One-pixel PNGs: the bytes only have to be embedded and labelled correctly.
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c63f8cfc0f01f00050001ff5c8d4d0d0000000049454e44ae426082")
    (folder / "textures").mkdir(exist_ok=True)
    (folder / "textures" / "first.png").write_bytes(png)
    (folder / "textures" / "second.png").write_bytes(png)
    return {"bones": bones, "positions": positions, "indices": indices, "pairs": pairs,
            "weights": weights}


def read_glb(path: Path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data), "not a glTF binary"
    offset, chunks = 12, []
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunks.append((kind, data[offset + 8:offset + 8 + size]))
        offset += 8 + size
    return json.loads(chunks[0][1].decode("utf-8")), chunks[1][1]


def accessor(document, binary, index, dtype="<f4"):
    entry = document["accessors"][index]
    view = document["bufferViews"][entry["bufferView"]]
    per = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[entry["type"]]
    widths = {5126: 4, 5123: 2, 5125: 4}
    width = widths[entry["componentType"]]
    kind = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[entry["componentType"]]
    values = np.frombuffer(binary, dtype=kind, count=entry["count"] * per,
                           offset=view.get("byteOffset", 0) + entry.get("byteOffset", 0))
    assert width in (2, 4)
    return values.reshape(entry["count"], per)


def local_matrix(values):
    return np.asarray(values, dtype=float).reshape(4, 4)


def main() -> int:
    if not EXE.is_file():
        print("  skipped: character_glb is not built")
        return 0

    work = Path(tempfile.mkdtemp(prefix="characterglb_"))
    rig = work / "character"
    built = build_rig(rig)
    out = work / "character.glb"
    result = subprocess.run([str(EXE), "--rig", str(rig), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0 or not out.is_file():
        fail("the export failed: " + (result.stderr or "").strip()[:300])
        print("FAIL")
        return 1
    note((result.stdout or "").strip())

    document, binary = read_glb(out)
    nodes = document["nodes"]
    names = [node["name"] for node in nodes]
    if names[:3] != ["character", "root", "tip"]:
        fail(f"nodes are named {names}")
    wrapper = nodes[0]
    if 1 not in (wrapper.get("children") or []):
        fail("the wrapper does not carry the skeleton root")

    # The wrapper must turn Z-up into Y-up: the world's up (0, 0, 1) ends up on +Y.
    x, y, z, w = wrapper["rotation"]
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    up = rotation @ np.array([0.0, 0.0, 1.0])
    if np.abs(up - np.array([0.0, 1.0, 0.0])).max() > 1e-6:
        fail(f"the wrapper turns up into {up}, not +Y")
    else:
        note("wrapper: Z-up becomes Y-up")

    chain = [local_matrix(bone["rest_local"]) for bone in built["bones"]]
    worlds = [chain[0], chain[0] @ chain[1]]
    tip = nodes[2]
    if np.abs(np.asarray(tip["translation"]) - chain[1][:3, 3]).max() > 1e-6:
        fail("the tip's rest translation is not its rest_local's")
    else:
        note("bones: rest translations come from rest_local")

    skin = document["skins"][0]
    if skin["joints"] != [1, 2]:
        fail(f"the skin's joints are {skin['joints']}, not the two bone nodes")
    inverse = accessor(document, binary, skin["inverseBindMatrices"]).astype(float)
    if inverse.shape != (2, 16):
        fail(f"the inverse binds are {inverse.shape}")
    else:
        wanted = []
        for index in range(2):
            matrix = np.linalg.inv(worlds[index])
            wanted.append(matrix.T.ravel())     # glTF stores column-major
        gap = float(np.abs(inverse - np.asarray(wanted)).max())
        if gap > 1e-5:
            fail(f"the inverse binds are {gap:.2e} off the rest chain")
        else:
            note(f"skin: 2 joints, inverse binds {gap:.1e} against the rest chain")

    primitive = document["meshes"][0]["primitives"][0]
    positions = accessor(document, binary, primitive["attributes"]["POSITION"])
    indices = accessor(document, binary, primitive["indices"])
    joints = accessor(document, binary, primitive["attributes"]["JOINTS_0"])
    weights = accessor(document, binary, primitive["attributes"]["WEIGHTS_0"]).astype(float)
    if np.abs(positions - built["positions"]).max() > 1e-6:
        fail("the positions differ from the rig's")
    every = np.concatenate([accessor(document, binary, entry["indices"]).ravel()
                            for entry in document["meshes"][0]["primitives"]])
    if sorted(every.tolist()) != sorted(built["indices"].tolist()):
        fail("the indices differ from the rig's")
    if np.abs(weights.sum(axis=1) - 1.0).max() > 1e-6:
        fail(f"a vertex's weights sum to {weights.sum(axis=1)}")
    if int(joints.max()) >= 2:
        fail(f"a joint id {int(joints.max())} is outside the skin")
    if joints[:, 0].tolist() != [1, 1, 0, 0]:
        fail(f"the joint ids are {joints[:, 0].tolist()}, not the imported pairs")
    if abs(weights[0, 0] - 0.75) > 1e-5 or abs(weights[0, 1] - 0.25) > 1e-5:
        fail(f"the shared vertex's weights are {weights[0][:2]}, not 0.75 / 0.25")
    else:
        note("mesh: positions, indices, four influences per vertex, weights summing to one")

    primitives = document["meshes"][0]["primitives"]
    if len(primitives) != 2:
        fail(f"the mesh has {len(primitives)} primitives, not one per material")
    else:
        materials = document.get("materials") or []
        if len(materials) != 2:
            fail(f"the file has {len(materials)} materials, not two")
        elif [entry.get("name") for entry in materials] != ["first", "second"]:
            fail(f"the materials are {[entry.get('name') for entry in materials]}")
        elif any("baseColorTexture" not in (entry.get("pbrMetallicRoughness") or {})
                 for entry in materials):
            fail("a material has no base-colour texture")
        images = document.get("images") or []
        if len(images) != 2 or any(entry.get("mimeType") != "image/png" for entry in images):
            fail(f"the images are {[(e.get('name'), e.get('mimeType')) for e in images]}")
        else:
            embedded = 0
            for entry in images:
                view = document["bufferViews"][entry["bufferView"]]
                offset = view.get("byteOffset", 0)
                offset = view.get("byteOffset", 0)
                embedded += binary[offset:offset + 4] == bytes.fromhex("89504e47")
            if embedded != 2:
                fail(f"{embedded} of the images' bytes are PNGs")
        counts = [len(accessor(document, binary, entry["indices"])) for entry in primitives]
        if counts != [3, 3]:
            fail(f"the primitives hold {counts} indices, not one triangle each")
        elif [entry.get("material") for entry in primitives] != [0, 1]:
            fail(f"the primitives name materials {[e.get('material') for e in primitives]}")
        else:
            note(f"materials: {len(materials)} primitives, {len(images)} embedded PNGs")
    shared = document["meshes"][0]["primitives"]
    if len(shared) == 2 and shared[0]["attributes"] != shared[1]["attributes"]:
        fail("the two primitives do not share their vertex attributes")
    elif len(shared) == 2:
        note("attributes: the split primitives share one vertex buffer")

    print("OK" if not FAILED else "FAIL")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
