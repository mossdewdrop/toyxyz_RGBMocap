"""Export the OSNet x0.25 person encoder to ONNX with a dynamic batch axis.

Input  (N, 3, 256, 128) RGB in [0, 1], already mean/std normalized by the caller.
Output (N, 4101) classifier logits, which the app L2-normalizes into embeddings.
"""
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "native_engine" / "onnx" / "osnet_x0_25.onnx"
WEIGHTS = ROOT / "models" / "reid" / "osnet_x0_25_msmt17.pth"
HEIGHT, WIDTH = 256, 128
BATCH = 4


def build():
    spec = importlib.util.spec_from_file_location("rgb_person_osnet", ROOT / "third_party" / "OSNet" / "osnet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.osnet_x0_25(num_classes=4101, pretrained=False).eval()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    return model


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    model = build()
    x = (torch.rand(BATCH, 3, HEIGHT, WIDTH, dtype=torch.float32) * 255).round().div_(255).contiguous()
    with torch.no_grad():
        reference = model(x).cpu().numpy()

    began = time.time()
    torch.onnx.export(model, (x,), str(OUT), opset_version=17,
                      input_names=["input"], output_names=["embedding"], do_constant_folding=True,
                      dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}}, dynamo=False)
    print("exported %.1fs %.1f MB %s" % (time.time() - began, OUT.stat().st_size / 1e6, OUT), flush=True)

    import onnxruntime as ort
    session = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    for batch in (1, 4, 7):
        sample = (torch.rand(batch, 3, HEIGHT, WIDTH) * 255).round().div_(255).contiguous().numpy()
        with torch.no_grad():
            expected = model(torch.from_numpy(sample)).cpu().numpy()
        got = session.run(None, {"input": sample})[0]
        delta = np.abs(got - expected)
        print(f"batch={batch} shape={got.shape} max_abs={delta.max():.3e} mean_abs={delta.mean():.3e}", flush=True)
    del reference
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
