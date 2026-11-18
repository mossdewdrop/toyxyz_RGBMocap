"""Parity check for the numpy body model against the vendored torch one.

`mocap/smpl_numpy.py` replaces SMPLMesh/SMPLSkeleton in the export and correction
paths, so it has to reproduce the reference forward: shape blend shapes, joint
regression, forward kinematics and linear blend skinning.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from mocap.runtime_registry import activate

    activate(ROOT, "flow")
    from mocap import flow_backend

    flow_backend.activate()

    import numpy as np
    import torch
    from flowhmr.core.bodymodels.smpl_skeleton import SMPLMesh, SMPLSkeleton
    from flowhmr.core.math.geometry import rot6d_to_rotation_matrix

    from mocap import smpl_numpy
    from mocap.models import BY_KEY

    path = BY_KEY["smplh"].path
    reference_mesh = SMPLMesh(model_path=str(path)).eval()
    reference_skel = SMPLSkeleton(model_path=str(path)).eval()
    ours = smpl_numpy.Model(path)
    print("model joints", ours.joint_count, "vertices", ours.v_template.shape[0],
          "posedirs", ours.posedirs.shape, flush=True)

    generator = np.random.default_rng(0)
    frames, joints = 3, ours.joint_count
    shapes = generator.standard_normal((1, 16)).astype(np.float32) * 0.5
    rot6d = generator.standard_normal((frames, joints, 6)).astype(np.float32)
    axes = rot6d.reshape(frames, joints, 3, 2)
    axes /= np.linalg.norm(axes, axis=2, keepdims=True)
    rot6d = axes.reshape(frames, joints, 6)
    trans = generator.standard_normal((frames, 3)).astype(np.float32)

    with torch.no_grad():
        skel = reference_skel.compute_j_shaped(torch.from_numpy(shapes))
        mesh = reference_mesh({"rot6d": torch.from_numpy(rot6d),
                               "shapes": torch.from_numpy(shapes),
                               "trans": torch.from_numpy(trans)})
        posed = reference_skel({"rot6d": torch.from_numpy(rot6d),
                                "shapes": torch.from_numpy(shapes),
                                "trans": torch.from_numpy(trans)})

    rest = ours.j_shaped(shapes)
    rot_mats = smpl_numpy.rot6d_to_matrix(rot6d)
    keypoints = ours.keypoints(rot_mats, shapes, trans)
    vertices = ours.vertices(rot_mats, shapes, trans)
    rotation_check = np.abs(rot_mats - rot6d_to_rotation_matrix(
        torch.from_numpy(rot6d)).numpy()).max()

    print("rot6d matrices     max %.3e" % rotation_check, flush=True)
    print("j_shaped           max %.3e" % np.abs(rest - skel.numpy()).max(), flush=True)
    print("keypoints3d        max %.3e" % np.abs(
        keypoints - posed["keypoints3d"].numpy()).max(), flush=True)
    print("vertices           max %.3e" % np.abs(
        vertices - mesh["vertices"].numpy()).max(), flush=True)
    print("surface scale      %.3f m" % np.abs(mesh["vertices"].numpy()).max(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
