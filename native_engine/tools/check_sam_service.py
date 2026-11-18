"""Parity check for sam_service.exe.

Sends the first test frame, box and intrinsics to the resident service and
compares the 3072-d token against `native_engine/data/sam_token.npz`, which
`sam_prototype_full.py` produced with the same inputs.

usage: python check_sam_service.py [--gpu] [--exe <path>]
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "projects" / "_native_features_test" / "gvhmr"
GOLDEN = ROOT / "native_engine" / "data" / "sam_token.npz"
MODELS = ROOT / "native_engine" / "onnx" / "sam"
CONSTANTS = ROOT / "native_engine" / "data" / "sam" / "constants.bin"


def main() -> int:
    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from mocap.native_sam import _dll_path as dll_path

    gpu = "--gpu" in sys.argv
    exe = ROOT / "native_engine" / "gpu_run" / "sam_service.exe" if gpu else \
        ROOT / "native_engine" / "build" / "sam_service.exe"
    if "--exe" in sys.argv:
        exe = Path(sys.argv[sys.argv.index("--exe") + 1])

    golden = np.load(GOLDEN)
    tracking = np.load(PROJECT / "tracking.npz")
    box = tracking["boxes"][0].astype(np.float32)
    intrinsic = tracking["K"].astype(np.float32)
    stream = cv2.VideoCapture(str(PROJECT / "input.mp4"))
    ok, frame = stream.read()
    stream.release()
    if not ok:
        raise RuntimeError("cannot read frame")
    height, width = frame.shape[:2]

    command = [str(exe), "--models", str(MODELS), "--constants", str(CONSTANTS)]
    if "--trace" in sys.argv:
        command.append("--trace")
    if gpu:
        command.append("--gpu")
    log = ROOT / "native_engine" / "data" / "sam_service.log"
    environment = dict(os.environ)
    if gpu:
        environment["PATH"] = dll_path(exe)
    with log.open("wb") as handle:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=handle, env=environment)
        repeat = 1
        if "--repeat" in sys.argv:
            repeat = max(1, int(sys.argv[sys.argv.index("--repeat") + 1]))
        try:
            times = []
            for _ in range(repeat):
                header = struct.pack("<4I", 0x314D4153, 1, width, height)
                process.stdin.write(header)
                process.stdin.write(frame.tobytes())
                process.stdin.write(box.tobytes())
                process.stdin.write(intrinsic.tobytes())
                process.stdin.flush()

                magic, count, dim, elapsed = struct.unpack("<4I", process.stdout.read(16))
                if magic != 0x324D4153:
                    raise RuntimeError("bad response magic 0x%08x" % magic)
                payload = process.stdout.read(count * dim * 4)
                native = np.frombuffer(payload, dtype=np.float32).reshape(count, dim)
                times.append(elapsed / 1000.0)
            if repeat > 1:
                print("per-call ms:", " ".join("%.0f" % value for value in times), flush=True)
            process.stdin.write(struct.pack("<4I", 0x314D4153, 0, 0, 0))
            process.stdin.flush()
            process.wait(timeout=30)
        finally:
            if process.poll() is None:
                process.kill()
            code = process.poll()
            if code is None:
                code = process.wait()
            print("service exit %d (0x%08x)" % (code, code & 0xFFFFFFFF), flush=True)
            print("service log:", log.read_text(errors="replace").strip()[-600:], flush=True)

    token = native[0][:3072]
    for name in ("native", "reference"):
        other = np.asarray(golden[name]).reshape(-1)
        for part, start, stop in (("all", 0, 3072), ("body", 0, 1024),
                                  ("left", 1024, 2048), ("right", 2048, 3072)):
            mine = token[start:stop]
            theirs = other[start:stop]
            delta = np.abs(mine - theirs)
            cosine = float(np.dot(mine, theirs) /
                           (np.linalg.norm(mine) * np.linalg.norm(theirs)))
            print("%-9s %-5s max %.3e mean %.6f cos %.6f" % (
                name, part, delta.max(), delta.mean(), cosine), flush=True)
    if "hand_boxes" in golden:
        mine = native[0][3081:3089]
        theirs = np.asarray(golden["hand_boxes"]).reshape(-1)
        print("boxes c++ %s" % (np.round(mine, 2).tolist(),), flush=True)
        print("      prototype %s diff %.3e" % (
            np.round(theirs, 2).tolist(), float(np.abs(mine - theirs).max())), flush=True)
    if "cam_t" in golden:
        for label, mine, theirs in (
                ("cam_t", native[0][3072:3075], np.asarray(golden["cam_t"]).reshape(-1)),
                ("hips", native[0][3075:3081], np.asarray(golden["hips"]).reshape(-1))):
            print("%-5s c++ %s prototype %s diff %.3e" % (
                label, np.round(mine, 4).tolist(), np.round(theirs, 4).tolist(),
                float(np.abs(mine - theirs).max())), flush=True)
    print("elapsed %.1f ms" % (elapsed / 1000.0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
