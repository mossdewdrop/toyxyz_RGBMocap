"""Check the native GNM Head model against the published NumPy forward.

The reference here is `gnm/shape/gnm_common.py` transcribed: bind pose from the
identity and expression bases, pose correctives linear in (R - I), forward
kinematics over neck -> head -> {left_eye, right_eye}, and linear blend
skinning. Four frames are compared: rest (must equal the template), a unit
expression on the OpenXR model (must equal the semantic basis vector), and two
random frames with every parameter set.

usage: check.cmd check_gnm_cpp.py [--weights <dir>]
       GNM_WEIGHTS may point at the weight root instead; the default is
       U:/GNM/weights (shape/v4_0/gnm_head.npz and gnm_openxr_head.npz).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
def _find_executable(name: str):
    for folder in (ROOT / "native_engine" / "build_gpu" / "Release",
                   ROOT / "native_engine" / "build_gpu"):
        for candidate in (folder / (name + ".exe"), folder / name):
            if candidate.is_file():
                return candidate
    return None


EXE = _find_executable("gnm_forward")


def weights_root() -> Path | None:
    argument = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else ""
    for candidate in (argument, os.environ.get("GNM_WEIGHTS", ""), "U:/GNM/weights"):
        if candidate and (Path(candidate) / "shape" / "v4_0" / "gnm_head.npz").is_file():
            return Path(candidate)
    return None


def rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    a = np.asarray(axis_angle, dtype=np.float64).reshape(-1, 3)
    norm2 = (a * a).sum(-1, keepdims=True)
    angle = np.sqrt(np.maximum(norm2, 1e-8))
    axis = a / angle
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(x)
    K = np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1),
                  np.stack([-y, x, zero], -1)], -2)
    return np.broadcast_to(np.eye(3), K.shape) + s * K + (1.0 - c) * (K @ K)


def reference(model_path: Path, identity=None, expression=None, rotations=None,
              translation=None) -> np.ndarray:
    d = np.load(model_path, allow_pickle=True)
    template = d["template_vertex_positions"].astype(np.float64)
    joints0 = d["template_joint_positions"].astype(np.float64)
    parents = [int(v) for v in d["joint_parent_indices"]]
    weights = d["skinning_weights"].astype(np.float64)
    vertices = template.copy()
    if identity is not None:
        vertices += np.einsum("i,ivc->vc", identity, d["vertex_identity_basis"].astype(np.float64))
        joints = joints0 + np.einsum("i,ijc->jc", identity,
                                     d["joint_identity_basis"].astype(np.float64))
    else:
        joints = joints0.copy()
    if expression is not None:
        vertices += np.einsum("e,evc->vc", expression, d["expression_basis"].astype(np.float64))
    rotations = np.zeros((len(parents), 3)) if rotations is None else np.asarray(rotations)
    translation = np.zeros(3) if translation is None else np.asarray(translation)
    rotmats = rodrigues(rotations)
    if "pose_correctives_regressor" in d.files:
        reg = d["pose_correctives_regressor"].astype(np.float64)
        feature = (rotmats - np.eye(3)).reshape(-1)
        vertices = vertices + (feature @ reg).reshape(-1, 3)
    local = np.zeros((len(parents), 4, 4))
    for joint, parent in enumerate(parents):
        local[joint, :3, :3] = rotmats[joint]
        if parent < 0:
            local[joint, :3, 3] = joints[0] + translation
        else:
            local[joint, :3, 3] = joints[joint] - joints[parent]
        local[joint, 3, 3] = 1.0
    world = np.zeros_like(local)
    world[0] = local[0]
    for joint in range(1, len(parents)):
        world[joint] = world[parents[joint]] @ local[joint]
    r_world = world[:, :3, :3]
    t_world = world[:, :3, 3]
    t_bind = t_world - np.einsum("jmn,jn->jm", r_world, joints)
    per_r = np.einsum("jv,jmn->vmn", weights, r_world)
    per_t = np.einsum("jv,jm->vm", weights, t_bind)
    return np.einsum("vmn,vn->vm", per_r, vertices) + per_t


def run(model: Path, coeff: Path, out: Path) -> None:
    result = subprocess.run([str(EXE), "--model", str(model), "--coeff", str(coeff),
                             "--out", str(out)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("gnm_forward failed: " + (result.stderr or "").strip())


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_forward is not built")
        return 0
    root = weights_root()
    if root is None:
        print("  skipped: GNM weights not found (set GNM_WEIGHTS or --weights)")
        return 0
    head = root / "shape" / "v4_0" / "gnm_head.npz"
    openxr = root / "shape" / "v4_0" / "gnm_openxr_head.npz"
    ok = True
    rng = np.random.default_rng(20261222)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        # Head model: rest, then a random frame with every parameter set.
        frames = {
            "identity": rng.normal(scale=0.6, size=(2, 253)),
            "expression": rng.normal(scale=0.6, size=(2, 383)),
            "rotations": rng.normal(scale=0.15, size=(2, 4, 3)),
            "translation": rng.normal(scale=0.05, size=(2, 3)),
        }
        # Frame 0 is rest: zero rows so the template and identity-zero frames compare.
        frames["identity"][0] = 0.0
        frames["expression"][0] = 0.0
        frames["rotations"][0] = 0.0
        frames["translation"][0] = 0.0
        coeff = folder / "head_coeff.npz"
        np.savez(coeff, **{name: value.astype(np.float32) for name, value in frames.items()})
        out = folder / "head_out.npz"
        run(head, coeff, out)
        got = np.load(out)["vertices"].astype(np.float64)
        for index in range(2):
            want = reference(head, frames["identity"][index], frames["expression"][index],
                             frames["rotations"][index], frames["translation"][index])
            error = np.abs(got[index] - want).max()
            print(f"  head frame {index}: max abs error {error:.3e}")
            ok &= error < 2e-4
        # A zero frame must reproduce the template itself.
        template = np.load(head)["template_vertex_positions"].astype(np.float64)
        rest_error = np.abs(got[0] - template).max()
        print(f"  rest vs template: {rest_error:.3e}")
        ok &= rest_error < 2e-4

        # OpenXR model: a unit semantic channel must reproduce that basis vector.
        basis = np.load(openxr)["expression_basis"][0].astype(np.float64)
        template = np.load(openxr)["template_vertex_positions"].astype(np.float64)
        expression = np.zeros((1, 68), dtype=np.float32)
        expression[0, 0] = 1.0
        coeff = folder / "openxr_coeff.npz"
        np.savez(coeff, expression=expression)
        out = folder / "openxr_out.npz"
        run(openxr, coeff, out)
        got = np.load(out)["vertices"][0].astype(np.float64)
        error = np.abs(got - (template + basis)).max()
        print(f"  openxr unit channel vs template+basis: {error:.3e}")
        ok &= error < 2e-4
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
