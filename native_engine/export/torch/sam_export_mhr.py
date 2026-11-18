"""Export the MHR body model with a depth-level (vectorised) forward pass.

The original proto walked the joint tree with one Python iteration per joint,
which the tracer expanded into ~21k nodes; the driver runs this graph 11 times per
frame, so node count is what costs time. Walking the tree one *level* at a time is
mathematically identical and roughly eight times smaller.

Verifies the new forward against the per-joint reference before exporting, then
checks the ONNX graph against eager torch.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
OUT = ROOT / "native_engine" / "onnx" / "sam"


def reference_skeleton_state(module, joint_parameters, quat_mul, quat_from_euler_xyz,
                             quat_to_matrix, LN2):
    """The per-joint loop the vectorised version must reproduce."""
    import torch

    shaped = joint_parameters.reshape(joint_parameters.shape[0], -1, 7)
    translation = shaped[..., 0:3] + module.joint_translation_offsets
    rotation = quat_mul(module.joint_prerotations, quat_from_euler_xyz(shaped[..., 3:6]))
    scale = torch.exp(shaped[..., 6:7] * LN2)
    local = torch.cat([translation, rotation, scale], dim=-1)

    world_t, world_q, world_s = [], [], []
    for joint in range(local.shape[1]):
        parent = int(module.joint_parents[joint])
        if parent < 0 or parent == joint:
            world_t.append(local[:, joint, 0:3])
            world_q.append(local[:, joint, 3:7])
            world_s.append(local[:, joint, 7:8])
            continue
        pt, pq, ps = world_t[parent], world_q[parent], world_s[parent]
        world_t.append(pt + ps * torch.einsum("bij,bj->bi", quat_to_matrix(pq),
                                             local[:, joint, 0:3]))
        world_q.append(quat_mul(pq, local[:, joint, 3:7]))
        world_s.append(ps * local[:, joint, 7:8])
    return torch.cat([torch.stack(world_t, 1), torch.stack(world_q, 1),
                      torch.stack(world_s, 1)], dim=-1)


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import onnx
    import torch

    torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
    from mocap.flow_sam import build_extractor
    import mhr_torch

    extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
    model = extractor.estimator.model
    mhr_torch.install(model)
    module = model.head_pose.mhr

    generator = torch.Generator().manual_seed(0)
    identity = torch.randn(2, 45, generator=generator)
    params = torch.randn(2, 204, generator=generator) * 0.1
    expr = torch.randn(2, 72, generator=generator) * 0.1

    with torch.no_grad():
        verts, skel = module(identity, params, expr)
        joint_parameters = torch.einsum(
            "dn,...n->...d", module.parameter_transform,
            torch.cat([params, torch.zeros_like(identity)], dim=1))
        reference = reference_skeleton_state(module, joint_parameters, mhr_torch.quat_mul,
                                             mhr_torch.quat_from_euler_xyz,
                                             mhr_torch.quat_to_matrix, mhr_torch.LN2)
    print("skeleton state diff %.3e (%s)" % (
        float((skel - reference).abs().max()), tuple(skel.shape)), flush=True)
    if float((skel - reference).abs().max()) > 1e-4:
        raise SystemExit("vectorised FK does not match the per-joint reference")

    class Front(torch.nn.Module):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner

        def forward(self, identity_coeffs, model_parameters, face_expr_coeffs):
            return self.owner(identity_coeffs, model_parameters, face_expr_coeffs)

    target = OUT / "mhr_plain_new.onnx"
    with torch.no_grad():
        torch.onnx.export(Front(module).eval(), (identity, params, expr), str(target),
                          opset_version=17,
                          input_names=["identity", "params", "expr"],
                          output_names=["verts", "skel"],
                          do_constant_folding=True, dynamo=False,
                          dynamic_axes={"identity": {0: "b"}, "params": {0: "b"},
                                        "expr": {0: "b"}, "verts": {0: "b"}, "skel": {0: "b"}})
    graph = onnx.load(str(target), load_external_data=False).graph
    empty = [n.name for n in graph.node if any(value == "" for value in n.input)]
    print("%s nodes=%d empty=%d size=%.1f MB" % (
        target.name, len(graph.node), len(empty), target.stat().st_size / 1e6), flush=True)
    if empty:
        print("empty inputs:", empty[:8], flush=True)

    import onnxruntime as ort
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    got = session.run(None, {"identity": identity.numpy(), "params": params.numpy(),
                             "expr": expr.numpy()})
    for name, mine, theirs in (("verts", got[0], verts), ("skel", got[1], skel)):
        delta = float(np.abs(mine - theirs.numpy()).max())
        print("onnx %-5s diff %.3e (scale %.2f)" % (
            name, delta, float(np.abs(theirs).max())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
