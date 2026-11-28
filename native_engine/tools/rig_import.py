"""Import a character rig and write the engine's rig descriptor.

Runs inside Blender, like ``blend_export_scene.py``: the engine never parses an
FBX, it starts Blender with this script and reads the two files it writes.

    blender --background --factory-startup --disable-autoexec \
            --python-exit-code 1 --python engine/rig_import.py -- \
            --source <character.fbx> --out <folder> [--kind fbx]

Output, all deterministic (no timestamps, stable ordering):

    <out>/rig.json   hierarchy, materials, buffer table, chain hints
    <out>/rig.bin    the float/int buffers the JSON refers to
    <out>/textures/  copies, only with --copy-textures

``rig.json`` is the contract the C++ side reads; ``rig.bin`` holds anything that
would make the JSON large (rest matrices, positions, skin weights).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

SCHEMA = "rgbmocap.rig/1"
FINGER_WORDS = ("thumb", "index", "middle", "ring", "little", "pinky", "finger",
                "親指", "人指", "中指", "薬指", "小指")
ACCESSORY_WORDS = ("cape", "skirt", "hair", "cloth", "tail", "ribbon", "scarf",
                   "mantle", "wing", "breast", "草", "髪")
BODY_WORDS = ("hips", "pelvis", "spine", "chest", "neck", "head", "shoulder",
              "clavicle", "arm", "forearm", "hand", "thigh", "shin", "calf",
              "leg", "foot", "toe", "ankle")


def log(message: str) -> None:
    print("@@RIG@@ " + message, flush=True)


def fail(message: str) -> "NoReturn":  # noqa: F821 - the annotation is documentation
    raise SystemExit("rig_import: " + message)


def sha256_of(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


class Buffers:
    """One binary blob with a name/offset table."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.table: list[dict[str, object]] = []

    def add(self, name: str, values, shape: list[int], kind: str) -> None:
        if kind == "f32":
            plain = [float(value) for value in values]
            payload = struct.pack("<%df" % len(plain), *plain) if plain else b""
        elif kind == "i32":
            plain = [int(value) for value in values]
            payload = struct.pack("<%di" % len(plain), *plain) if plain else b""
        else:
            fail("unknown buffer kind " + kind)
        offset = len(self.data)
        self.data.extend(payload)
        self.table.append({"name": name, "dtype": kind, "offset": offset,
                           "count": len(plain), "shape": shape})

    def write(self, path: Path) -> None:
        path.write_bytes(bytes(self.data))


def world_matrix(obj) -> Matrix:
    return obj.matrix_world.copy()


def topology(children: int) -> str:
    """What the bone does structurally — a fact, not a guess about anatomy.

    A fan (four or more children) is how accessory chains start: capes, hair and
    cloth are all one bone that owns many short leaves. Reporting the fan is what
    lets the mapper keep them out of the body without trusting a name.
    """
    if children == 0:
        return "leaf"
    if children == 1:
        return "chain"
    if children <= 3:
        return "branch"
    return "fan"


def name_hint(name: str) -> str | None:
    """A vocabulary hint only: anonymous rigs get nothing, and that is fine."""
    lowered = name.lower()
    if any(word in lowered for word in FINGER_WORDS):
        return "finger"
    if any(word in lowered for word in ACCESSORY_WORDS):
        return "accessory"
    if any(word in lowered for word in BODY_WORDS):
        return "body"
    return None


def import_fbx(path: Path) -> None:
    properties = bpy.ops.import_scene.fbx.get_rna_type().properties.keys()
    arguments = {"filepath": str(path), "global_scale": 1.0, "use_prepost_rot": True,
                 "ignore_leaf_bones": True, "automatic_bone_orientation": False}
    if "use_anim" in properties:
        arguments["use_anim"] = False
    result = bpy.ops.import_scene.fbx(**arguments)
    if "FINISHED" not in result:
        fail("Blender could not import " + path.name)


def unit_name(scale: float) -> str:
    """The file's units, inferred from the armature's world scale."""
    for factor, name in ((1.0, "m"), (0.01, "cm"), (0.001, "mm"), (0.0254, "in"),
                         (0.3048, "ft")):
        if abs(scale - factor) <= factor * 1e-3:
            return name
    return "unknown"


def collect_armatures() -> list[dict]:
    records = []
    for armature in [item for item in bpy.data.objects if item.type == "ARMATURE"]:
        matrix = world_matrix(armature)
        scale = matrix.to_scale()
        bones = list(armature.data.bones)
        index_of = {bone.name: number for number, bone in enumerate(bones)}
        children: dict[str, list[str]] = {bone.name: [] for bone in bones}
        for bone in bones:
            if bone.parent is not None:
                children[bone.parent.name].append(bone.name)

        def subtree(name: str) -> list[str]:
            out = [name]
            for child in children[name]:
                out.extend(subtree(child))
            return out

        def depth(name: str) -> int:
            level = 0
            bone = armature.data.bones[name]
            while bone.parent is not None:
                bone = bone.parent
                level += 1
            return level

        entries = []
        rest = []
        inverse = []
        for bone in bones:
            joints = subtree(bone.name)
            leaves = sum(1 for joint in joints if not children[joint])
            # Blender's `Bone.matrix_local` is the bone's rest matrix in *armature*
            # space, so the parent-relative one has to be derived: composing the
            # absolute matrices down a chain is what a mapper would get wrong.
            absolute = bone.matrix_local
            rest_local = (absolute if bone.parent is None
                          else bone.parent.matrix_local.inverted_safe() @ absolute)
            world = matrix @ absolute
            rest.extend(world.translation[:])
            # Row-major inverse of the world rest matrix: the matrix that takes a
            # vertex written in world space into this bone's frame.
            for row in world.inverted_safe():
                inverse.extend(row[:])
            entries.append({
                "name": bone.name,
                "parent": index_of[bone.parent.name] if bone.parent is not None else -1,
                "depth": depth(bone.name),
                "length": round(float(bone.length) * float(scale.x), 9),
                "leaves": leaves,
                "topology": topology(len(children[bone.name])),
                "name_hint": name_hint(bone.name),
                "rest_local": [round(float(value), 9) for row in rest_local for value in row],
            })
        records.append({
            "name": armature.name,
            "matrix_world": [round(float(value), 9) for row in matrix for value in row],
            "roots": [bone.name for bone in bones if bone.parent is None],
            "bones": entries,
            "rest": rest,
            "inverse_bind": inverse,
            "scale": [round(float(value), 9) for value in scale],
            # The armature object's own scale is the file's unit: a rig authored in
            # inches arrives at 0.0254. Recorded so a consumer never has to guess why
            # `local` translations are 40 where the rest positions are 1.0166.
            "unit_scale": round(float(scale.x), 9),
            "source_units": unit_name(float(scale.x)),
        })
    return records


def collect_meshes(bone_names: list[str], buffers: Buffers) -> list[dict]:
    records = []
    for obj in sorted([item for item in bpy.data.objects if item.type == "MESH"],
                      key=lambda item: item.name):
        matrix = world_matrix(obj)
        mesh = obj.data
        positions: list[float] = []
        for vertex in mesh.vertices:
            world = matrix @ vertex.co
            positions.extend((world.x, world.y, world.z))
        triangles: list[int] = []
        for polygon in mesh.polygons:
            loop = list(polygon.vertices)
            if len(loop) < 3:
                continue
            for corner in range(1, len(loop) - 1):
                triangles.extend((loop[0], loop[corner], loop[corner + 1]))
        uv: list[float] = []
        if mesh.uv_layers.active is not None:
            for loop_uv in mesh.uv_layers.active.data:
                uv.extend((loop_uv.uv[0], loop_uv.uv[1]))

        # Skin: only groups that name a bone of the character armature, sorted so the
        # file does not depend on the group order Blender happened to assign.
        bone_index = {name: number for number, name in enumerate(bone_names)}
        weights: list[tuple[int, int, float]] = []
        for vertex in mesh.vertices:
            for group in vertex.groups:
                if group.group >= len(obj.vertex_groups):
                    continue
                name = obj.vertex_groups[group.group].name
                if name not in bone_index:
                    continue
                if group.weight <= 0.0:
                    continue
                weights.append((vertex.index, bone_index[name], float(group.weight)))
        weights.sort(key=lambda item: (item[0], -item[2], item[1]))

        stem = "mesh_" + str(len(records))
        buffers.add(stem + "_positions", positions, [len(positions) // 3, 3], "f32")
        buffers.add(stem + "_indices", triangles, [len(triangles) // 3, 3], "i32")
        buffers.add(stem + "_uv", uv, [len(uv) // 2, 2], "f32")
        buffers.add(stem + "_weights", [item[2] for item in weights], [len(weights)], "f32")
        buffers.add(stem + "_pairs", [value for item in weights for value in item[:2]],
                    [len(weights), 2], "i32")

        materials = []
        for material in mesh.materials:
            if material is None:
                materials.append({"name": "", "textures": []})
                continue
            textures = []
            if material.use_nodes:
                for node in material.node_tree.nodes:
                    if node.type in ("TEX_IMAGE", "TEX_ENVIRONMENT") and node.image is not None:
                        image = node.image
                        textures.append({
                            "slot": node.name,
                            "file": os.path.basename(bpy.path.abspath(image.filepath)),
                            "source": image.filepath,
                            "packed": bool(image.packed_file is not None),
                        })
            materials.append({"name": material.name, "textures": textures})

        records.append({
            "name": obj.name,
            "vertices": len(mesh.vertices),
            "triangles": len(triangles) // 3,
            "uv_layers": [layer.name for layer in mesh.uv_layers],
            "vertex_groups": [group.name for group in obj.vertex_groups],
            "materials": materials,
            "matrix_world": [round(float(value), 9) for row in matrix for value in row],
            "shape_keys": [key.name for key in mesh.shape_keys.key_blocks]
            if mesh.shape_keys is not None else [],
            "buffers": {"positions": stem + "_positions", "indices": stem + "_indices",
                        "uv": stem + "_uv", "weights": stem + "_weights",
                        "pairs": stem + "_pairs"},
            "weights": len(weights),
        })
    return records


def copy_textures(source: Path, meshes: list[dict], out: Path) -> None:
    target = out / "textures"
    target.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for mesh in meshes:
        for material in mesh["materials"]:
            for texture in material["textures"]:
                name = texture["file"]
                if not name or name in seen:
                    continue
                candidate = Path(bpy.path.abspath(texture["source"]))
                if not candidate.is_file():
                    candidate = source.parent / name
                if not candidate.is_file():
                    continue
                seen.add(name)
                (target / name).write_bytes(candidate.read_bytes())
                log("texture " + name)


def main() -> int:
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--kind", default="fbx")
    parser.add_argument("--copy-textures", action="store_true")
    options = parser.parse_args(arguments)

    source = Path(options.source)
    out = Path(options.out)
    if not source.is_file():
        fail("no such file: " + str(source))
    if options.kind != "fbx":
        fail("only FBX import is implemented in this milestone (" + options.kind + ")")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_fbx(source)
    armatures = collect_armatures()
    if not armatures:
        fail("the file has no armature")
    if len(armatures) > 1:
        log("note: %d armatures; the first one is the character" % len(armatures))

    buffers = Buffers()
    for index, armature in enumerate(armatures):
        count = len(armature["bones"])
        buffers.add("armature_%d_rest" % index, armature.pop("rest"), [count, 3], "f32")
        buffers.add("armature_%d_inverse_bind" % index, armature.pop("inverse_bind"),
                    [count, 16], "f32")
    meshes = collect_meshes([bone["name"] for bone in armatures[0]["bones"]], buffers)

    out.mkdir(parents=True, exist_ok=True)
    buffers.write(out / "rig.bin")
    descriptor = {
        "schema": SCHEMA,
        "source_file": source.name,
        "source_sha256": sha256_of(source),
        "kind": options.kind,
        "units": "m",
        "up": "z",
        "blender": bpy.app.version_string,
        "import": {"global_scale": 1.0, "use_prepost_rot": True,
                   "ignore_leaf_bones": True, "automatic_bone_orientation": False},
        "conventions": {
            "rest_positions": "world metres, one xyz per bone",
            "rest_local": "parent-relative rest matrix in armature space; the root's is armature-absolute. Multiply the chain by matrix_world to reach world",
            "inverse_bind": "row-major inverse of the world rest matrix, per bone",
            "vertices": "world metres", "weights": "raw, not normalised"},
        "armatures": armatures,
        "meshes": meshes,
        "buffers": buffers.table,
    }
    # Round-trip through a stable encoding: sorted keys, one line per record, so two
    # imports of the same file hash the same.
    (out / "rig.json").write_text(json.dumps(descriptor, ensure_ascii=False, sort_keys=True),
                                  encoding="utf-8")
    if options.copy_textures:
        copy_textures(source, meshes, out)

    digest = hashlib.sha256((out / "rig.json").read_bytes()).hexdigest()
    log("bones=%d meshes=%d vertices=%d weights=%d digest=%s"
        % (len(armatures[0]["bones"]), len(meshes),
           sum(mesh["vertices"] for mesh in meshes),
           sum(mesh["weights"] for mesh in meshes), digest[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
