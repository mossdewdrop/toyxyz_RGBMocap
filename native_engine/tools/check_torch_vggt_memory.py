"""Measure the deployed torch VGGT (bf16) memory footprint for comparison."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GIB = 1024 ** 3


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as upstream
    upstream()

    import psutil
    import torch
    from flowhmr.utils.runtime_vggt_camera import DEFAULT_VGGT_OMEGA_CKPT, _load_vggt_model

    process = psutil.Process()
    print("before   private %.2f GiB" % (process.memory_info().private / GIB), flush=True)
    model = _load_vggt_model(DEFAULT_VGGT_OMEGA_CKPT,
                             torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                             camera_only=True)
    print("loaded   private %.2f GiB" % (process.memory_info().private / GIB), flush=True)
    print("dtype", next(model.parameters()).dtype, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
