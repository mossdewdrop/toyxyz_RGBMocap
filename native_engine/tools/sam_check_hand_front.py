"""Locate the divergence in the hand head's enable_hand_model branch."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native_engine" / "proto"))
LOG = ROOT / "native_engine" / "data" / "hand_front_check.txt"


def main() -> int:
    lines = []
    try:
        from mocap.runtime_registry import activate
        activate(ROOT, "flow")
        from mocap.flow_backend import activate as activate_flow_upstream
        activate_flow_upstream()

        import torch
        torch.cuda.get_device_capability = lambda *_a, **_k: (9, 0)
        import types
        from mocap.flow_sam import build_extractor
        import mhr_torch
        import mhr_head_torch

        extractor = build_extractor(torch.device("cpu"), fast=True, low_memory=False)
        model = extractor.estimator.model
        mhr_torch.install(model)
        mhr_head_torch.install(model)
        head = model.head_pose_hand
        head._front = types.MethodType(mhr_head_torch.make_front(), head)

        generator = torch.Generator().manual_seed(3)
        pose = torch.randn(1, 1024, generator=generator)
        prev = model.init_pose.weight.detach().clone()
        with torch.no_grad():
            full = head._head_forward_core(pose, prev)
            identity, params, expr = head._front(pose, prev)

        lines.append("params diff %.3e  my %s ref %s" % (
            float((params - full[11]).abs().max()), tuple(params.shape), tuple(full[11].shape)))
        lines.append("shape diff %.3e" % float((identity - full[4]).abs().max()))
        lines.append("expr diff %.3e" % float((expr - full[7]).abs().max()))
        lines.append("ref first8 " + str([round(v, 3) for v in full[11][0, :8].tolist()]))
        lines.append("my  first8 " + str([round(v, 3) for v in params[0, :8].tolist()]))
        lines.append("ref 136:144 " + str([round(v, 3) for v in full[11][0, 136:144].tolist()]))
        lines.append("my  136:144 " + str([round(v, 3) for v in params[0, 136:144].tolist()]))
        lines.append("ref rot euler " + str([round(v, 3) for v in full[1][0].tolist()]))
        lines.append("nonzero my params %d / ref %d" % (
            int((params != 0).sum()), int((full[11] != 0).sum())))
    except Exception:
        lines.append(traceback.format_exc())
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
