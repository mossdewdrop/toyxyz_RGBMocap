"""Import a character rig and write the engine's rig descriptor.

Runs inside Blender, like ``blend_export_scene.py``: the engine never parses an
FBX, it starts Blender with this script and reads the two files it writes.

    blender --background --factory-startup --disable-autoexec \
            --python-exit-code 1 --python engine/rig_import.py -- \
            --source <character.fbx|character.pmx|folder.zip> --out <folder> [--kind fbx|pmx]

Output, all deterministic (no timestamps, stable ordering):

    <out>/rig.json   hierarchy, materials, buffer table, chain hints
    <out>/rig.bin    the float/int buffers the JSON refers to
    <out>/textures/  copies, only with --copy-textures

A `.zip` is a character folder — the model and the textures beside it — unpacked next to the
upload before the import, since a texture reference inside a PMX is relative to the model.

``rig.json`` is the contract the C++ side reads; ``rig.bin`` holds anything that
would make the JSON large (rest matrices, positions, skin weights).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
# Controllers, not anatomy. MMD and Blender rigs both fill a character with IK targets,
# deform copies and dummies; naming that class is what keeps the mapper from hanging a leg
# on 足IK親 instead of 足, and an arm chain on 腕xcIK.L instead of 腕捩.L. A twist bone
# (捩) is the opposite case — it carries the limb — so it is deliberately not in here.
HELPER_WORDS = ("dummy", "shadow", "ofset", "offset", "補助", "ターゲット", "ＩＫ")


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


# -- what the FBX itself says about its units --------------------------------
# A file rebuilt by a converter or a DCC round-trip often carries a unit that its
# numbers do not match: 3ds Max writes the scene in centimetres while the meshes
# are metre-sized, and the exporter wraps those nodes in a 100x local scaling that
# a parent divides back out. Blender's importer then believes the label and the
# character arrives a hundred times too small. The file's own record is read here
# so the import can correct the scale instead of trusting it.

def _fbx_property(stream) -> object:
    code = stream.read(1).decode("latin-1")
    if code == "Y":
        return struct.unpack("<h", stream.read(2))[0]
    if code == "C":
        return stream.read(1)[0]
    if code == "I":
        return struct.unpack("<i", stream.read(4))[0]
    if code == "F":
        return struct.unpack("<f", stream.read(4))[0]
    if code == "D":
        return struct.unpack("<d", stream.read(8))[0]
    if code == "L":
        return struct.unpack("<q", stream.read(8))[0]
    if code in "fdlib":
        count, encoding, length = struct.unpack("<III", stream.read(12))
        payload = stream.read(length)
        if encoding == 1:
            import zlib
            payload = zlib.decompress(payload)
        return list(struct.unpack("<%d%s" % (count, {"f": "f", "d": "d", "l": "q",
                                                     "i": "i", "b": "b"}[code]), payload))
    if code in "SR":
        length = struct.unpack("<I", stream.read(4))[0]
        return stream.read(length).decode("latin-1", "replace")
    raise ValueError("unknown FBX property code " + repr(code))


def _fbx_node(stream):
    head = stream.read(13)
    if len(head) < 13:
        return None
    end, properties, _ = struct.unpack("<III", head[:12])
    if end == 0:
        return None
    name = stream.read(head[12]).decode("latin-1")
    values = [_fbx_property(stream) for _ in range(properties)]
    children = []
    while stream.tell() < end:
        child = _fbx_node(stream)
        if child is None:
            break
        children.append(child)
    stream.seek(end)
    return {"name": name, "props": values, "children": children}


def _fbx_entries(node, key):
    """The `P` records of a node's Properties70 block, as name -> value.

    A compound record carries one value per component after the flag, which is how
    `Lcl Scaling` arrives: three doubles where `UnitScaleFactor` has one.
    """
    out = {}
    for child in node["children"]:
        if child["name"] != "Properties70":
            continue
        for entry in child["children"]:
            if entry["name"] == "P" and entry["props"]:
                values = entry["props"][4:]
                out[str(entry["props"][0])] = values[0] if len(values) == 1 else list(values)
    return out


def fbx_units(path: Path) -> dict:
    record = {"creator": "", "unit_scale_factor": None, "original_unit_scale_factor": None,
              "models": 0, "models_at_100": 0, "models_at_0_01": 0}
    try:
        with path.open("rb") as stream:
            header = stream.read(27)
            if len(header) < 27 or not header.startswith(b"Kaydara FBX Binary"):
                return record  # an ASCII FBX, or not an FBX: the label is all we have
            stream.seek(27)
            for _ in range(64):
                node = _fbx_node(stream)
                if node is None:
                    break
                if node["name"] == "Creator" and node["props"]:
                    record["creator"] = str(node["props"][0])
                elif node["name"] == "GlobalSettings":
                    settings = _fbx_entries(node, "P")
                    record["unit_scale_factor"] = settings.get("UnitScaleFactor")
                    record["original_unit_scale_factor"] = settings.get(
                        "OriginalUnitScaleFactor")
                elif node["name"] == "Objects":
                    for model in node["children"]:
                        if model["name"] != "Model":
                            continue
                        record["models"] += 1
                        scaling = _fbx_entries(model, "P").get("Lcl Scaling")
                        if not isinstance(scaling, (list, tuple)) or len(scaling) != 3:
                            continue
                        # A uniform 100x (or its reciprocal) is the wrapper; anything
                        # near 1 is the ordinary per-node scale every FBX carries.
                        if all(abs(float(value) - 100.0) <= 0.5 for value in scaling):
                            record["models_at_100"] += 1
                        elif all(abs(float(value) - 0.01) <= 5e-5 for value in scaling):
                            record["models_at_0_01"] += 1
    except (OSError, ValueError, struct.error, EOFError):
        return record
    return record


def unit_label(scale: float) -> str:
    """The unit an FBX `UnitScaleFactor` names: it counts centimetres per unit."""
    for factor, name in ((1.0, "cm"), (2.54, "in"), (100.0, "m"), (0.01, "mm"),
                         (30.48, "ft"), (0.1, "dm")):
        if abs(scale - factor) <= factor * 1e-3:
            return name
    return "unknown (UnitScaleFactor %g)" % scale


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
    if any(word in lowered for word in HELPER_WORDS):
        return "helper"
    # `IK` as its own ASCII word: rigs suffix their controllers with it (足IK, SplineIK),
    # and as a bare substring it would also catch names like "strike".
    run = ""
    for letter in lowered + " ":
        if "a" <= letter <= "z":
            run += letter
            continue
        if run == "ik":
            return "helper"
        run = ""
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


def import_glb(path: Path) -> None:
    """glTF/GLB/VRM through Blender's own importer.

    The importer turns the file's Y-up into Blender's Z-up and builds the armature,
    vertex groups and (a VRM's) shape keys with the file's own names, which
    collect_armatures and collect_meshes read the way they read an FBX import.
    """
    result = bpy.ops.import_scene.gltf(filepath=str(path))
    if "FINISHED" not in result:
        fail("Blender could not import " + path.name)


# One MMD unit is eight centimetres — the scale the reference importer uses, and what
# turns a 20-unit PMX into a 1.6 m character.
MMD_UNIT = 0.08


def vendored_addons() -> Path | None:
    """The folder holding MMD Tools and the OpenCC it imports.

    Shipped beside this script as `engine/mmd_tools` + `engine/opencc`; the source
    tree keeps both under third_party. OpenCC is the pure-Python reimplementation,
    so the pair works wherever Blender runs.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parents[1] / "third_party" / "character_import",
                      here.parent / "third_party" / "character_import"):
        if (candidate / "mmd_tools" / "__init__.py").is_file():
            return candidate
    return None


def import_pmx(path: Path) -> None:
    """PMX through MMD Tools: Blender has no reader for it of its own.

    The bones keep the PMX's own names. MMD Tools renames the standard ones to Blender's
    `足.L`/`腕.R` by default, and that is what breaks the MMD motion downstream: the retarget
    take is written on the rig's hierarchy, and `vmd_export` matches a take to the model by bone
    name — a renamed take matches only the bones MMD Tools left alone, which is how a real
    character take failed with "cannot measure a leg on both the PMX and the take".
    """
    folder = vendored_addons()
    if folder is None:
        fail("mmd_tools is not installed beside rig_import.py; PMX needs it")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import addon_utils
    addon_utils.enable("mmd_tools", default_set=False, persistent=False)
    result = bpy.ops.mmd_tools.import_model(filepath=str(path), types={"MESH", "ARMATURE"},
                                            scale=MMD_UNIT, rename_bones=False,
                                            log_level="ERROR")
    if "FINISHED" not in result:
        fail("MMD Tools could not import " + path.name)


MODEL_SUFFIXES = (".pmx", ".pmd", ".fbx", ".glb", ".gltf", ".blend", ".vrm")


def member_path(info, codec="cp437") -> "Path | None":
    """The name a zip member was meant to have.

    A zip written on Windows stores its names in the packer's code page without the UTF-8
    flag, so the standard library hands them back decoded as cp437 and `codec` reads the
    author's name back — the same names the texture references inside a PMX are written in.
    Newer stdlibs decode those names themselves, seen in a cp437 re-encode failing.
    """
    name = info.filename
    if not info.flag_bits & 0x800:
        try:
            name = name.encode("cp437").decode(codec)
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    parts = [part for part in name.replace("\\", "/").split("/")
             if part not in ("", ".", "..") and not part.endswith(":")]
    return Path(*parts) if parts else None


def archive_codec(bundle) -> str:
    """The code page an archive's member names are written in, judged over the whole set.

    Japanese MMD packs write cp932 and Chinese repacks cp936, and a cp936 name can survive
    cp932 by wearing halfwidth katakana where the author wrote kanji — so the codec whose
    reading of every member decodes cleanest wins, cp932 first because that is what MMD
    ships in.
    """
    raws = []
    for info in bundle.infolist():
        if info.flag_bits & 0x800:
            continue
        try:
            raws.append(info.filename.encode("cp437"))
        except UnicodeEncodeError:
            return "cp437"
    best, best_penalty = "cp437", None
    for codec in ("cp932", "cp936", "cp950", "cp949"):
        penalty = 0
        for raw in raws:
            try:
                text = raw.decode(codec)
            except UnicodeDecodeError:
                penalty += 10 ** 6
                continue
            penalty += sum(1 for ch in text if 0xFF61 <= ord(ch) <= 0xFF9F)
        if best_penalty is None or penalty < best_penalty:
            best, best_penalty = codec, penalty
    return best


def unpack_archive(archive: Path) -> Path:
    """A character travels as a folder: a model plus the textures beside it.

    One file upload cannot carry that, so a zip is unpacked next to the upload and the model
    inside is what gets imported — relative texture references then resolve as they did on the
    author's disk, which is the only way the textures are found at all.
    """
    import shutil
    import zipfile

    room = archive.parent / (archive.stem + ".unpacked")
    if room.is_dir():
        shutil.rmtree(room)
    room.mkdir(parents=True)
    total = 0
    with zipfile.ZipFile(archive) as bundle:
        codec = archive_codec(bundle)
        for info in bundle.infolist():
            if info.is_dir():
                continue
            relative = member_path(info, codec)
            if relative is None:
                continue
            total += info.file_size
            if total > (2 << 30):
                fail("the archive expands past 2 GiB")
            destination = room / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle.read(info))
    # Shallowest first, then by the order of MODEL_SUFFIXES, so a bundle that also ships a
    # preview .blend imports the model it was published for.
    found = sorted((path for path in room.rglob("*") if path.is_file()),
                   key=lambda path: (len(path.relative_to(room).parts),
                                     MODEL_SUFFIXES.index(path.suffix.lower())
                                     if path.suffix.lower() in MODEL_SUFFIXES else len(MODEL_SUFFIXES),
                                     str(path)))
    model = next((path for path in found if path.suffix.lower() in MODEL_SUFFIXES), None)
    if model is None:
        fail("the archive holds no model (" + " ".join(MODEL_SUFFIXES) + "): " + str(archive))
    log("unpacked %s -> %s" % (archive.name, model.relative_to(room)))
    return model


def character_kind(path: Path, given: str) -> str:
    """What the file is, read from its own header first and its name second.

    The stage names the kind from the extension, but an upload can arrive with any
    name; PMX starts with its own magic and FBX with Kaydara's or a `; FBX` ASCII
    header, and a file that says neither keeps what the caller said.
    """
    try:
        with path.open("rb") as stream:
            header = stream.read(23)
    except OSError:
        return given
    if header.startswith(b"PMX "):
        return "pmx"
    if header.startswith(b"Kaydara FBX Binary") or header.startswith(b"; FBX"):
        return "fbx"
    # glTF and anything wearing it (.glb binary, .vrm which is a GLB) go through the one
    # glTF importer; a .gltf is JSON text and has no magic, so the name decides.
    if header.startswith(b"glTF"):
        return "glb"
    if path.suffix.lower() == ".pmx":
        return "pmx"
    if path.suffix.lower() in (".vrm", ".glb", ".gltf"):
        return "glb"
    return given


def unit_name(scale: float) -> str:
    """The file's units, inferred from the armature's world scale."""
    for factor, name in ((1.0, "m"), (0.01, "cm"), (0.001, "mm"), (0.0254, "in"),
                         (0.3048, "ft"), (MMD_UNIT, "mmd")):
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


def decided_scale(height: float, record: dict) -> tuple[float, str]:
    """The factor that brings the imported character into metres, and the evidence.

    A figure between 5 cm and 20 m is taken as it arrived. Outside that band the
    numbers are a unit error, not a small character, and the correction is the power
    of ten that lands the figure near 1.7 m — which is also what the 100x wrapper in
    a converted file asks for, in either direction.
    """
    if 0.05 <= height <= 20.0:
        return 1.0, "measures %.3f m" % height
    if height <= 0.0:
        # A rig whose rest bones span no height — a face head's single head bone, say —
        # says nothing about units; take the file as it arrived.
        return 1.0, "height cannot be measured (%.4f m)" % height
    factor = 10.0 ** int(round(math.log10(1.7 / height)))
    note = "measured %.4f m" % height
    if record.get("models_at_100", 0):
        note += "; %d of %d model nodes carry Lcl Scaling 100" % (
            record["models_at_100"], record["models"])
    if record.get("unit_scale_factor") is not None:
        note += "; the file says %s" % unit_label(float(record["unit_scale_factor"]))
    return factor, note


def apply_scale(record: dict, factor: float) -> None:
    """Bake a uniform factor into an armature's world geometry.

    A uniform scale leaves the parent-relative matrices alone — the factor cancels
    between parent and child — so only four things move: the rest positions, the
    world matrix, the 3x3 block of the inverse binds (which inverts by division)
    and the recorded object scale.
    """
    if factor == 1.0:
        return
    record["rest"] = [value * factor for value in record["rest"]]
    inverse = record["inverse_bind"]
    for base in range(0, len(inverse), 16):
        for row in range(3):
            for column in range(3):
                inverse[base + row * 4 + column] /= factor
    matrix = record["matrix_world"]
    for row in range(3):
        for column in range(4):
            matrix[row * 4 + column] *= factor
    record["scale"] = [value * factor for value in record["scale"]]
    record["unit_scale"] = record["unit_scale"] * factor


def measured_lengths(armature: dict) -> list[float]:
    """Each bone's length as the joints actually sit: the mean distance to its children.

    Blender has no tail to measure on a joint-only FBX and fills the same default in
    for every bone, so a rig whose declared lengths never vary is carrying that
    default rather than a measurement — and a leaf drawn at it covers a whole body.
    """
    bones = armature["bones"]
    rest = armature["rest"]
    children: list[list[int]] = [[] for _ in bones]
    for index, bone in enumerate(bones):
        if 0 <= bone["parent"] < len(bones):
            children[bone["parent"]].append(index)
    lengths = []
    for index, bone in enumerate(bones):
        kids = children[index]
        if not kids:
            lengths.append(0.0)
            continue
        total = 0.0
        for kid in kids:
            total += math.dist(rest[index * 3:index * 3 + 3], rest[kid * 3:kid * 3 + 3])
        lengths.append(total / len(kids))
    return lengths


def spread_of(values: list[float]) -> float:
    """The standard deviation over the mean: 0 when every length is the same default."""
    present = [value for value in values if value > 0.0]
    if len(present) < 2:
        return 0.0
    mean = sum(present) / len(present)
    if mean <= 0.0:
        return 0.0
    variance = sum((value - mean) ** 2 for value in present) / len(present)
    return math.sqrt(variance) / mean


def collect_meshes(bone_names: list[str], buffers: Buffers, scale: float = 1.0) -> list[dict]:
    records = []
    # Blender 5.3's glTF importer adds a hidden "Icosphere" (bone-shape display) into its
    # own "glTF_not_exported" collection; it is not part of the model.
    meshes = [item for item in bpy.data.objects if item.type == "MESH"
              and all(collection.name != "glTF_not_exported"
                      for collection in item.users_collection)]
    for obj in sorted(meshes, key=lambda item: item.name):
        matrix = world_matrix(obj)
        mesh = obj.data
        # Vertices are split by (vertex, uv). Blender keeps texture coordinates per face corner,
        # and every indexed consumer — glTF's TEXCOORD_0, the preview's baked stream — indexes
        # them per vertex; a seam carries two coordinates for one vertex and has to become two
        # vertices, or the reader silently takes whichever corner came first.
        uv_layer = mesh.uv_layers.active
        positions: list[float] = []
        uv: list[float] = []
        split_index: dict[tuple[int, float, float], int] = {}
        vertex_of_split: list[int] = []
        triangles: list[int] = []
        # Which material slot each triangle belongs to: the mesh's polygons carry the index,
        # and the fan below turns one polygon into one or more triangles. Without this a glTF
        # can only guess, and every consumer of the mesh shows one material for all of it.
        triangle_materials: list[int] = []
        for polygon in mesh.polygons:
            loop = list(polygon.vertices)
            if len(loop) < 3:
                continue
            coordinates = []
            if uv_layer is not None:
                for offset in range(polygon.loop_total):
                    data = uv_layer.data[polygon.loop_start + offset]
                    coordinates.append((round(data.uv[0], 6), round(data.uv[1], 6)))
            corners = []
            for corner, vertex_index in enumerate(loop):
                pair = coordinates[corner] if coordinates else (0.0, 0.0)
                key = (vertex_index, pair[0], pair[1])
                index = split_index.get(key)
                if index is None:
                    world = matrix @ mesh.vertices[vertex_index].co
                    index = len(vertex_of_split)
                    split_index[key] = index
                    vertex_of_split.append(vertex_index)
                    positions.extend((world.x * scale, world.y * scale, world.z * scale))
                    uv.extend(pair)
                corners.append(index)
            for corner in range(1, len(corners) - 1):
                triangles.extend((corners[0], corners[corner], corners[corner + 1]))
                triangle_materials.append(int(polygon.material_index))

        # Skin: only groups that name a bone of the character armature, sorted so the
        # file does not depend on the group order Blender happened to assign. A split vertex
        # carries its original vertex's weights.
        bone_index = {name: number for number, name in enumerate(bone_names)}
        original_weights: dict[int, list[tuple[int, float]]] = {}
        for vertex in mesh.vertices:
            for group in vertex.groups:
                if group.group >= len(obj.vertex_groups):
                    continue
                name = obj.vertex_groups[group.group].name
                if name not in bone_index:
                    continue
                if group.weight <= 0.0:
                    continue
                original_weights.setdefault(vertex.index, []).append(
                    (bone_index[name], float(group.weight)))
        weights: list[tuple[int, int, float]] = []
        for split, original in enumerate(vertex_of_split):
            for bone, weight in sorted(original_weights.get(original, []),
                                       key=lambda item: (-item[1], item[0])):
                weights.append((split, bone, weight))
        weights.sort(key=lambda item: (item[0], -item[2], item[1]))

        stem = "mesh_" + str(len(records))
        buffers.add(stem + "_positions", positions, [len(positions) // 3, 3], "f32")
        buffers.add(stem + "_indices", triangles, [len(triangles) // 3, 3], "i32")
        buffers.add(stem + "_materials", triangle_materials, [len(triangle_materials)], "i32")
        buffers.add(stem + "_uv", uv, [len(uv) // 2, 2], "f32")
        buffers.add(stem + "_weights", [item[2] for item in weights], [len(weights)], "f32")
        buffers.add(stem + "_pairs", [value for item in weights for value in item[:2]],
                    [len(weights), 2], "i32")

        # Shape keys: each key's displacement of the bind mesh, in the same world metres
        # and split-vertex order as `positions`, so a viewer can apply expression weights
        # (`face_arkit.json`) to the character. Row 0 (Basis) is zero so a key's row is its
        # index in `shape_keys`.
        shape_keys = [key.name for key in mesh.shape_keys.key_blocks] \
            if mesh.shape_keys is not None else []
        shape_deltas: list[float] = []
        if len(shape_keys) > 1:
            rotation = matrix.to_3x3()
            blocks = mesh.shape_keys.key_blocks
            basis = blocks[0].data
            for key_index in range(len(shape_keys)):
                if key_index == 0:
                    shape_deltas.extend([0.0] * (len(vertex_of_split) * 3))
                    continue
                block = blocks[key_index].data
                for original in vertex_of_split:
                    delta = block[original].co - basis[original].co
                    world = rotation @ delta
                    shape_deltas.extend((world.x * scale, world.y * scale, world.z * scale))
            buffers.add(stem + "_shape_deltas", shape_deltas,
                        [len(shape_keys), len(vertex_of_split), 3], "f32")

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
            "vertices": len(vertex_of_split),
            "triangles": len(triangles) // 3,
            "uv_layers": [layer.name for layer in mesh.uv_layers],
            "vertex_groups": [group.name for group in obj.vertex_groups],
            "materials": materials,
            "matrix_world": [round(float(value), 9) for row in matrix for value in row],
            "shape_keys": shape_keys,
            "buffers": {"positions": stem + "_positions", "indices": stem + "_indices",
                        "uv": stem + "_uv", "weights": stem + "_weights",
                        "pairs": stem + "_pairs", "materials": stem + "_materials",
                        **({"shape_deltas": stem + "_shape_deltas"}
                           if shape_deltas else {})},
            "weights": len(weights),
        })
    return records


# Extensions every consumer decodes as-is: the page's createImageBitmap and the
# GLB writer's mime sniffing both read png and jpeg only. A PMX's .tga is the
# common anything-else, and leaving it in place turns every material untextured —
# one flat colour over the whole model. Blender has the image decoded already, so
# the copy re-encodes it as png and the records are pointed at the new name.
WEB_SAFE = {".png", ".jpg", ".jpeg"}


def copy_textures(source: Path, meshes: list[dict], out: Path) -> None:
    target = out / "textures"
    target.mkdir(parents=True, exist_ok=True)
    published: dict[str, str] = {}
    for mesh in meshes:
        for material in mesh["materials"]:
            for texture in material["textures"]:
                name = texture["file"]
                if not name:
                    continue
                if name in published:
                    texture["file"] = published[name]
                    continue
                candidate = Path(bpy.path.abspath(texture["source"]))
                if not candidate.is_file():
                    candidate = source.parent / name
                if not candidate.is_file():
                    continue
                if candidate.suffix.lower() in WEB_SAFE:
                    (target / name).write_bytes(candidate.read_bytes())
                    published[name] = name
                    log("texture " + name)
                    continue
                stem = name.rsplit(".", 1)[0] if "." in name else name
                converted = stem + ".png"
                try:
                    image = bpy.data.images.load(str(candidate))
                    # A freshly loaded image reads its file lazily, and neither
                    # has_data nor reload() pulls the buffer in on its own;
                    # saving before that fails with "does not have any image
                    # data". Touching the pixels is what forces the read.
                    if not image.has_data:
                        image.pixels[0]
                except RuntimeError:
                    log("texture " + name + " unreadable, left out")
                    continue
                try:
                    image.filepath_raw = str(target / converted)
                    image.file_format = "PNG"
                    image.save()
                except RuntimeError as problem:
                    bpy.data.images.remove(image)
                    log("texture " + name + " not saved as png: " + str(problem))
                    continue
                bpy.data.images.remove(image)
                published[name] = converted
                texture["file"] = converted
                log("texture " + name + " -> " + converted)


def set_anatomical_tails() -> None:
    """The glTF importer ends a bone at its first child, and a VRoid rig parks its
    skirt/hair physics bones (J_Sec) under the thighs and hands: a femur whose tail
    points at a skirt bone draws as a shin, a hand as a nub. Re-point each bone at its
    anatomical child — the non-physics child with the largest subtree — and keep the
    physics bones' own sticks short, so the rig reads like the character. Tails do not
    enter the descriptor's rest positions or inverse bind; this is display only."""
    physics = ("j_sec", "transferable")

    def physical(name: str) -> bool:
        flat = name.lower()
        return any(word in flat for word in physics)

    for armature in [item for item in bpy.data.objects if item.type == "ARMATURE"]:
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit = armature.data.edit_bones
            children: dict[str, list[str]] = {bone.name: [] for bone in edit}
            for bone in edit:
                if bone.parent is not None:
                    children[bone.parent.name].append(bone.name)

            def subtree(name: str) -> int:
                return 1 + sum(subtree(child) for child in children[name])

            moves = []
            for bone in edit:
                anatomical = [child for child in children[bone.name]
                              if not physical(child)]
                if anatomical:
                    best = max(anatomical, key=lambda name: subtree(name))
                    moves.append((bone.name, edit[best].head.copy()))
                elif not children[bone.name] and physical(bone.name) \
                        and bone.parent is not None:
                    direction = bone.head - bone.parent.head
                    if direction.length > 1e-6:
                        moves.append((bone.name, bone.head + direction.normalized()
                                      * min(direction.length, 0.05)))
            for name, tail in moves:
                bone = edit[name]
                if (tail - bone.head).length > 1e-5:
                    bone.tail = tail
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")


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
    if source.suffix.lower() == ".zip":
        source = unpack_archive(source)
    kind = character_kind(source, options.kind)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind == "pmx":
        import_pmx(source)
    elif kind == "fbx":
        import_fbx(source)
    elif kind == "glb":
        import_glb(source)
    else:
        fail("no importer for character kind " + kind)
    if kind == "glb":
        set_anatomical_tails()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import tpose_normalize
        tpose = tpose_normalize.normalize_tpose(
            next((item for item in bpy.data.objects if item.type == "ARMATURE"), None),
            [item for item in bpy.data.objects if item.type == "MESH"
             and all(collection.name != "glTF_not_exported"
                     for collection in item.users_collection)])
    else:
        tpose = []
    armatures = collect_armatures()
    if not armatures:
        fail("the file has no armature")
    if len(armatures) > 1:
        log("note: %d armatures; the first one is the character" % len(armatures))

    rest = armatures[0]["rest"]
    height = max(rest[2::3]) - min(rest[2::3])
    record = fbx_units(source) if kind == "fbx" else {}
    factor, note = decided_scale(height, record)
    for armature in armatures:
        apply_scale(armature, factor)
    if factor != 1.0:
        log("scale: x%g to metres (%s)" % (factor, note))
    # Blender answers a joint-only rig with the same default length for every bone;
    # the joints are what exists, so they are what the length is measured from.
    if spread_of([bone["length"] for bone in armatures[0]["bones"]]) < 0.02:
        measured = measured_lengths(armatures[0])
        for bone, value in zip(armatures[0]["bones"], measured):
            bone["length"] = round(float(value), 9)
        log("lengths: every declared length is the same default; %d bones measured "
            "from their joints instead" % len(measured))

    buffers = Buffers()
    for index, armature in enumerate(armatures):
        count = len(armature["bones"])
        buffers.add("armature_%d_rest" % index, armature.pop("rest"), [count, 3], "f32")
        buffers.add("armature_%d_inverse_bind" % index, armature.pop("inverse_bind"),
                    [count, 16], "f32")
    meshes = collect_meshes([bone["name"] for bone in armatures[0]["bones"]], buffers, factor)

    out.mkdir(parents=True, exist_ok=True)
    buffers.write(out / "rig.bin")
    descriptor = {
        "schema": SCHEMA,
        "source_file": source.name,
        "source_sha256": sha256_of(source),
        "kind": kind,
        "units": "m",
        "up": "z",
        "blender": bpy.app.version_string,
        "import": ({"global_scale": 1.0, "use_prepost_rot": True,
                    "ignore_leaf_bones": True, "automatic_bone_orientation": False}
                   if kind == "fbx" else {"importer": "blender gltf"}),
        # What the file said about its units and what was done about it: a character
        # that arrives a hundred times too small is a unit label that lied, and the
        # correction belongs in the record rather than in a silent multiplication.
        "normalized": {"factor": factor, "height_before": round(float(height), 9),
                       "note": note, "creator": record.get("creator", ""),
                       "unit_scale_factor": record.get("unit_scale_factor"),
                       "models_at_100": record.get("models_at_100", 0),
                       "models_at_0_01": record.get("models_at_0_01", 0)},
        # The arm-chain rest bones levelled to a true T-pose (a VRM may be authored
        # with drooped shoulders; every consumer — take, blend bake, page bind —
        # inherits the rest, so the rest itself is corrected here, mesh included).
        "tpose": tpose,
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
    # Textures before the write: a non-web-safe source is re-encoded as png and the
    # records are renamed in place, so the descriptor has to be serialized after the
    # copy has made its changes, not before.
    if options.copy_textures:
        copy_textures(source, meshes, out)
    (out / "rig.json").write_text(json.dumps(descriptor, ensure_ascii=False, sort_keys=True),
                                  encoding="utf-8")

    digest = hashlib.sha256((out / "rig.json").read_bytes()).hexdigest()
    log("bones=%d meshes=%d vertices=%d weights=%d digest=%s"
        % (len(armatures[0]["bones"]), len(meshes),
           sum(mesh["vertices"] for mesh in meshes),
           sum(mesh["weights"] for mesh in meshes), digest[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
