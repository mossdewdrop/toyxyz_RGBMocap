"""Parity check for flow_dit_service.exe.

Drives the C++ sampler with the same latent/conditioning as an ONNX loop run in
Python and compares the two. The Python loop itself is validated against torch by
`check_flow_dit.py`, so agreement here means the C++ integrator is correct.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "native_engine" / "onnx" / "flow" / "denoise_step.onnx"
FRAMES = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--frames"), 24))
STEPS = 20


def main() -> int:
    import numpy as np
    import onnxruntime as ort

    sys.path.insert(0, str(ROOT))
    from mocap.native_dit import _dll_path

    gpu = "--gpu" in sys.argv
    exe = ROOT / "native_engine" / "gpu_run" / "flow_dit_service.exe" if gpu else \
        ROOT / "native_engine" / "build" / "flow_dit_service.exe"

    generator = np.random.default_rng(0)
    latent = generator.standard_normal((1, FRAMES, 491), dtype=np.float32)
    feature = generator.standard_normal((1, FRAMES, 3072)).astype(np.float32)
    camera_R = generator.standard_normal((1, FRAMES, 9)).astype(np.float32)

    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(MODEL), providers=providers)
    dt = 1.0 / STEPS
    state = latent.copy()
    for index in range(STEPS):
        time = dt * index
        predicted = session.run(None, {
            "x": state, "feature": feature, "camera_R": camera_R,
            "vtxt": np.zeros((1, 1, 768), np.float32),
            "timesteps": np.array([time], np.float32),
            "x_mask": np.ones((1, FRAMES), bool),
            "ctxt_mask": np.ones((1, FRAMES), bool)})[0]
        state = state + dt * (predicted - state) / max(1.0 - time, dt)
    print("python loop done", flush=True)

    command = [str(exe), "--model", str(MODEL), "--steps", str(STEPS)]
    if gpu:
        command.append("--gpu")
    log = ROOT / "native_engine" / "data" / "flow_dit_service.log"
    environment = dict(os.environ)
    if gpu:
        environment["PATH"] = _dll_path(exe)
    with log.open("wb") as handle:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=handle, env=environment)
        try:
            process.stdin.write(struct.pack("<2I", 0x31544944, FRAMES))
            process.stdin.write(latent.tobytes())
            process.stdin.write(feature.tobytes())
            process.stdin.write(camera_R.tobytes())
            process.stdin.flush()
            magic, frames, dim, elapsed = struct.unpack("<4I", process.stdout.read(16))
            if magic != 0x32544944 or frames != FRAMES or dim != 491:
                raise RuntimeError("bad response header")
            payload = process.stdout.read(frames * dim * 4)
            native = np.frombuffer(payload, dtype=np.float32).reshape(1, frames, dim)
            process.stdin.write(struct.pack("<2I", 0x31544944, 0))
            process.stdin.flush()
            process.wait(timeout=30)
        finally:
            if process.poll() is None:
                process.kill()
            print("service log:", log.read_text(errors="replace").strip()[-400:], flush=True)

    delta = np.abs(native - state)
    print("c++ vs python loop: max %.3e mean %.6e (scale %.3f)" % (
        delta.max(), delta.mean(), float(np.abs(state).max())), flush=True)
    print("elapsed %.1f ms for %d steps" % (elapsed / 1000.0, STEPS), flush=True)
    return 0 if delta.max() < 1e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
