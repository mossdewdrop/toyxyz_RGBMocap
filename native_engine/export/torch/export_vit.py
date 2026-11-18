"""Export ViTPose-H and HMR2 to ONNX and check ONNX Runtime parity."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "GVHMR"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

OUT = ROOT / "native_engine" / "onnx"
DATA = ROOT / "native_engine" / "data"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)


class TensorWrap(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, dict):
            return tuple(out[k] for k in sorted(out) if torch.is_tensor(out[k]))
        if isinstance(out, (list, tuple)):
            return tuple(o for o in out if torch.is_tensor(o))
        return out


def parity(name, module, wrapper, shape, dynamic=False):
    x = (torch.rand(*shape, dtype=torch.float32) * 2 - 1).contiguous()
    module.eval()
    export_module = module if not wrapper else (module if isinstance(module, nn.Module) and wrapper is True else wrapper)
    if wrapper is True:
        export_module = TensorWrap(module)
    with torch.no_grad():
        out_t = export_module(x)
    refs = [out_t] if torch.is_tensor(out_t) else [o for o in out_t if torch.is_tensor(o)]
    refs = [r.detach().cpu().numpy() for r in refs]

    target = OUT / name / (name + ".onnx")
    target.parent.mkdir(parents=True, exist_ok=True)
    began = time.time()
    dynamic_axes = None
    if dynamic:
        dynamic_axes = {"input": {0: "batch"}}
        for i in range(len(refs)):
            dynamic_axes["out%d" % i] = {0: "batch"}
    torch.onnx.export(export_module, (x,), str(target), opset_version=17,
                      input_names=["input"], output_names=["out%d" % i for i in range(len(refs))],
                      do_constant_folding=True, dynamic_axes=dynamic_axes, dynamo=False)
    print("%s exported %.1fs %.1f MB" % (name, time.time() - began, target.stat().st_size / 1e6), flush=True)

    import onnxruntime as ort
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    t0 = time.time()
    outs = session.run(None, {"input": x.numpy()})
    print("%s ort %.2fs outputs=%d shapes=%s" % (name, time.time() - t0, len(outs),
                                                [list(o.shape) for o in outs]), flush=True)
    for i, (a, b) in enumerate(zip(refs, outs)):
        if a.shape != b.shape:
            print("  out%d SHAPE MISMATCH %s vs %s" % (i, a.shape, b.shape))
            continue
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        print("  out%d max %.4g mean %.3g rel %.3g" % (
            i, diff.max(), diff.mean(), diff.max() / max(1e-9, np.abs(a).max())), flush=True)
    x.numpy().tofile(DATA / (name + "_input.bin"))
    for i, o in enumerate(outs):
        np.ascontiguousarray(o).tofile(DATA / (name + "_ref.bin") if i == 0 else DATA / (name + "_ref%d.bin" % i))


def export_vitpose(dynamic=False):
    from hmr4d.utils.preproc.vitpose_pytorch.src.vitpose_infer.model_builder import build_model
    model = build_model("ViTPose_huge_coco_256x192", str(ROOT / "models" / "vitpose" / "vitpose-h-multi-coco.pth"))
    print("vitpose type", type(model).__name__, flush=True)
    parity("vitpose", model, True, (1, 3, 256, 192), dynamic=dynamic)


def export_hmr2(dynamic=False):
    from hmr4d.network.hmr2 import load_hmr2
    model = load_hmr2(ROOT / "models" / "hmr2" / "epoch=10-step=25000.ckpt")
    print("hmr2 type", type(model).__name__, flush=True)
    inner = model.model if hasattr(model, "model") else model

    class HMR2Wrap(nn.Module):
        def __init__(self, hmr):
            super().__init__()
            self.hmr = hmr

        def forward(self, x):
            return self.hmr({"img": x}, feat_mode=True)

    parity("hmr2", inner, HMR2Wrap(inner), (1, 3, 256, 256), dynamic=dynamic)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dynamic = "--dynamic" in sys.argv[1:]
    which = args[0] if args else "all"
    if which in ("all", "vitpose"):
        export_vitpose(dynamic)
    if which in ("all", "hmr2"):
        export_hmr2(dynamic)
