"""Locate where the fp16 VGGT graph goes non-finite: structural or overflow."""
from __future__ import annotations

import subprocess
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FLOW = ROOT / "native_engine" / "onnx" / "flow"
EXE = ROOT / "native_engine" / "gpu_run" / "vggt_service.exe"


def run(model: Path, images, label: str) -> None:
    import numpy as np
    from mocap.native_vggt import _dll_path

    environment = dict(__import__("os").environ)
    environment["PATH"] = _dll_path(EXE)
    frames, height, width = images.shape[1], images.shape[3], images.shape[4]
    process = subprocess.Popen([str(EXE), "--model", str(model), "--gpu"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, env=environment)
    try:
        process.stdin.write(struct.pack("<4I", 0x31544756, frames, height, width))
        process.stdin.write(np.ascontiguousarray(images, np.float32).tobytes())
        process.stdin.flush()
        magic, got, dim, _ = struct.unpack("<4I", process.stdout.read(16))
        payload = process.stdout.read(got * dim * 4)
        values = np.frombuffer(payload, dtype=np.float32).reshape(got, dim)
        finite = np.isfinite(values)
        print("%-26s %-10s nan=%d/%d finite_frac=%.3f first=%s" % (
            model.name, label, int((~finite).sum()), values.size,
            float(finite.mean()), np.round(values[0, :3], 4).tolist()), flush=True)
    finally:
        try:
            process.stdin.write(struct.pack("<2I", 0x31544756, 0))
            process.stdin.flush()
        except OSError:
            pass
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> int:
    import numpy as np

    rng = np.random.default_rng(0)
    shape = (1, 2, 3, 288, 512)
    cases = {"zeros": np.zeros(shape, np.float32),
             "uniform": rng.random(shape, dtype=np.float32)}
    for label, images in cases.items():
        for name in ("vggt_pose_enc.onnx", "vggt_pose_enc_fp16.onnx"):
            run(FLOW / name, images, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
