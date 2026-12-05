"""Normalize a character's rest pose to a T-pose: arms horizontal, mesh baked.

A VRM is not obliged to be authored in a true T-pose — VRoid exports arms a couple
of degrees below horizontal and collar bones sloping visibly down. That rest then
reaches everything downstream: the retarget take copies it, the blend delta bake
preserves it (`posed = delta @ rest_world`), and the page's bind shape is it, so
the character renders with permanently lowered shoulders. The retarget itself is
world-faithful — it compensates a non-T rest when driving — so the fix is to give
every consumer a rest that already agrees with the standard: rotate the arm-chain
bones to horizontal inside Blender, bake the mesh through the armature modifier
while the pose is live, then make the pose the new rest.

Runs inside Blender (imported by rig_import.py and blend_export_scene.py, which
pass the armature and its meshes). Shape keys survive: each key is re-evaluated
through the posed rig and its stored positions become the deformed delta, so
expressions still layer on the baked basis.
"""
from __future__ import annotations

import math
import re

import bpy
from mathutils import Matrix, Vector

# A bone is in the arm chain when its name names a role and a side; the side
# keeps "Armature" (a bone named after the object) and centred bones out.
_ROLE_ORDER = {"collar": 0, "primary": 1, "secondary": 2}


def _side(name: str) -> str | None:
    lowered = name.lower()
    flat = re.sub(r"[^a-z0-9]", "", lowered)
    if "left" in flat:
        return "l"
    if "right" in flat:
        return "r"
    tokens = [token for token in re.split(r"[^a-z0-9]+", lowered) if token]
    if "l" in tokens:
        return "l"
    if "r" in tokens:
        return "r"
    return None


def _role(name: str) -> str | None:
    flat = re.sub(r"[^a-z0-9_]", "", name.lower())
    if any(word in flat for word in ("forearm", "lowerarm", "lower_arm", "elbow")):
        return "secondary"
    if any(word in flat for word in ("clavicle", "shoulder")):
        return "collar"
    if any(word in flat for word in ("upperarm", "upper_arm", "arm")):
        return "primary"
    return None


def _physical(name: str) -> bool:
    return not any(word in name.lower() for word in ("j_sec", "transferable"))


def _subtree_size(bone) -> int:
    count = 0
    stack = [bone]
    while stack:
        count += 1
        stack.extend(stack.pop().children)
    return count


def _anatomical_child(pose_bone):
    kids = [child for child in pose_bone.children if _physical(child.name)]
    if not kids:
        return None
    return max(kids, key=_subtree_size)


def _candidates(arm):
    found = []
    for bone in arm.pose.bones:
        role = _role(bone.name)
        if role is None or _side(bone.name) is None:
            continue
        if _anatomical_child(bone) is None:
            continue
        found.append((role, bone))
    found.sort(key=lambda item: (_ROLE_ORDER[item[0]], item[1].name))
    return found


def _rotate_arm_rest(arm, log):
    """One bone at a time, root-first: the minimal rotation that levels the
    bone's joint-to-child-joint direction, applied about the joint so the head
    stays. Children ride along, so each later bone is measured after its
    parent's rotation landed."""
    view_layer = bpy.context.view_layer
    up = arm.matrix_world.inverted().to_3x3() @ Vector((0.0, 0.0, 1.0))
    if up.length < 1e-9:
        return []
    up.normalize()
    applied = []
    for role, bone in _candidates(arm):
        child = _anatomical_child(bone)
        head = bone.matrix.translation
        direction = child.matrix.translation - head
        length = direction.length
        if length < 1e-9:
            continue
        unit = direction / length
        lift = unit.dot(up)
        if abs(lift) < 1e-6:  # already horizontal
            continue
        levelled = unit - up * lift
        if levelled.length < 1e-6:  # vertical: no horizontal projection
            continue
        rotation = unit.rotation_difference(levelled.normalized()).to_matrix().to_4x4()
        bone.matrix = (Matrix.Translation(head) @ rotation
                       @ Matrix.Translation(-head)) @ bone.matrix
        view_layer.update()
        applied.append({"bone": bone.name, "role": role,
                        "degrees": round(math.degrees(math.asin(max(-1.0, min(1.0, lift)))), 3)})
    if applied:
        log("tpose: levelled " + ", ".join(
            "%s %+.2f deg" % (item["bone"], item["degrees"]) for item in applied))
    return applied


def _bake_meshes(meshes):
    """Deform every mesh through the live pose, shape keys included: the basis is
    the posed mesh, and each key's stored positions become its deformed delta
    over that basis, so an expression still layers the same way it did."""
    import numpy as np

    view_layer = bpy.context.view_layer
    for obj in meshes:
        if obj.type != "MESH":
            continue
        keys = list(obj.data.shape_keys.key_blocks) if obj.data.shape_keys else []
        saved = [key.value for key in keys]
        inverse = obj.matrix_world.inverted()
        count = len(obj.data.vertices)

        def evaluated_local() -> "np.ndarray":
            view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            baked = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
            flat = np.empty(count * 3, dtype=np.float64)
            baked.vertices.foreach_get("co", flat)
            bpy.data.meshes.remove(baked)
            world = np.column_stack([flat.reshape(count, 3), np.ones(count)])
            return (np.array(inverse) @ world.T).T[:, :3]

        for key in keys:
            key.value = 0.0
        basis = evaluated_local()
        deltas = {}
        for key in keys:
            key.value = 1.0
            deltas[key.name] = evaluated_local() - basis
            key.value = 0.0
        obj.data.vertices.foreach_set("co", basis.reshape(-1))
        for key in keys:
            key.data.foreach_set("co", (basis + deltas[key.name]).reshape(-1))
        for key, value in zip(keys, saved):
            key.value = value
        obj.data.update()


def _apply_as_rest(arm):
    view_layer = bpy.context.view_layer
    view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.pose.transforms_clear()
    bpy.ops.object.mode_set(mode="OBJECT")
    view_layer.update()


def normalize_tpose(arm, meshes, log=print) -> list:
    """Level the arm chain's rest, bake the mesh through it, and keep the pose
    as the new rest. Returns the applied rotations (empty when the rest was
    already a T-pose, in which case nothing is touched)."""
    if arm is None or arm.type != "ARMATURE":
        return []
    applied = _rotate_arm_rest(arm, log)
    if not applied:
        return []
    _bake_meshes(meshes)
    _apply_as_rest(arm)
    return applied
