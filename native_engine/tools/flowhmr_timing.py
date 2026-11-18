"""Time the FlowHMR DiT alone with synthetic tokens of a real clip length."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 147


def main() -> int:
    from mocap.runtime_registry import activate
    activate(ROOT, "flow")
    from mocap.flow_backend import activate as activate_flow_upstream
    activate_flow_upstream()

    import numpy as np
    import torch
    from flowhmr.pipeline.v2m_inference import build_pipeline, load_yaml, build_feature_dict
    from mocap.models import BY_KEY
    from mocap.flow_backend import load_tensor

    checkpoint = BY_KEY["flowhmr"].path
    config = load_yaml(str(BY_KEY["flow_config"].path))
    config["network_module_args"].update(attention_backend="query_batched",
                                         attention_query_chunk_size=256)
    began = time.time()
    pipeline = build_pipeline(config, device="cuda", ckpt=str(checkpoint), validation_steps=20)
    weights = load_tensor(checkpoint)
    weights = weights.get("model_state_dict", weights.get("state_dict", weights))
    if any(name not in weights or tuple(weights[name].shape) != tuple(value.shape)
           for name, value in pipeline.named_parameters()):
        raise ValueError("checkpoint does not match the pipeline")
    print("pipeline built %.1fs" % (time.time() - began), flush=True)

    torch.manual_seed(0)
    tokens = torch.randn(FRAMES, 3072, dtype=torch.float32)
    rt = torch.eye(4, dtype=torch.float32)[None].repeat(FRAMES, 1, 1)
    from mocap.flow_camera import relative_camera
    feature = build_feature_dict(tokens, relative_camera(rt), torch.device("cuda"))

    with torch.inference_mode():
        began = time.time()
        output = pipeline.generate(feature=feature, seeds=[0], length=FRAMES, cfg_scale=1.0)
        elapsed = time.time() - began
    print("generate %d frames: %.2fs (%.0f ms/frame, %.1f ms/ODE-step)"
          % (FRAMES, elapsed, 1000 * elapsed / FRAMES, 1000 * elapsed / 20), flush=True)
    for key, value in output.items():
        if torch.is_tensor(value):
            print("  ", key, tuple(value.shape), flush=True)
        else:
            print("  ", key, type(value).__name__, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
