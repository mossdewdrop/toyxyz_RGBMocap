"""Export YOLOv8x to ONNX and check ONNX Runtime parity against PyTorch."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Ultralytics 8.2 predates torch 2.6 weights_only defaults; weights are hash-pinned.
_load = torch.load


def _trusted_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _load(*args, **kwargs)


torch.load = _trusted_load

from ultralytics import YOLO  # noqa: E402

OUT = ROOT / "native_engine" / "onnx"
DATA = ROOT / "native_engine" / "data"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

weights = ROOT / "models" / "yolo" / "yolov8x.pt"
target = OUT / "yolov8x.onnx"

print("exporting", weights, flush=True)
began = time.time()
model = YOLO(str(weights))
path = model.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False, half=False, device="cpu")
path = Path(str(path))
if path.resolve() != target.resolve():
    os.replace(path, target)
print("exported %.1fs" % (time.time() - began), target, target.stat().st_size, flush=True)

torch.manual_seed(0)
x = (torch.rand(1, 3, 640, 640, dtype=torch.float32) * 255).round() / 255.0
x = x.contiguous()

net = model.model.float().eval()
with torch.no_grad():
    out_t = net(x)
if isinstance(out_t, (list, tuple)):
    out_t = out_t[0]
ref = out_t.detach().cpu().numpy()
print("torch output", ref.shape, ref.dtype, flush=True)

import onnxruntime as ort  # noqa: E402

session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
names = [i.name for i in session.get_inputs()]
feeds = {names[0]: x.numpy()}
t0 = time.time()
outs = session.run(None, feeds)
print("ort run %.3fs outputs=%d" % (time.time() - t0, len(outs)), flush=True)
o = outs[0]
print("ort output", o.shape, o.dtype, flush=True)

ref.tofile(DATA / "yolo_ref.bin")
np.ascontiguousarray(o).tofile(DATA / "yolo_ort.bin")
x.numpy().tofile(DATA / "yolo_input.bin")
(DATA / "yolo_meta.txt").write_text("input %s\noutput0 %s\n" % (list(x.shape), list(o.shape)), encoding="utf-8")

if ref.shape == o.shape:
    diff = np.abs(ref.astype(np.float64) - o.astype(np.float64))
    print("max abs diff %.6g  mean %.6g  rel %.3g" % (
        diff.max(), diff.mean(), diff.max() / max(1e-9, np.abs(ref).max())), flush=True)
else:
    print("shape mismatch", ref.shape, o.shape, flush=True)
