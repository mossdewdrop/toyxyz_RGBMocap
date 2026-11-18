"""Check the preview encoder: frames in, a decodable MP4 out.

The writer converts BGR24 to NV12 with the decoder's own matrix and hands the
frames to the Media Foundation H.264 encoder. This encodes a synthetic sequence,
decodes it back with our reader and compares the pixels, which catches an
unplayable file, a wrong size or frame rate, and a broken colour conversion.

usage: check.cmd check_preview_encode_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENCODE = ROOT / "native_engine" / "build_gpu" / "Release" / "preview_encode.exe"
DECODE = ROOT / "native_engine" / "build_gpu" / "Release" / "video_probe.exe"
WIDTH, HEIGHT, COUNT, FPS = 160, 96, 16, 30.0
MEAN_LIMIT = 6.0    # grey levels lost to 4:2:0 and H.264
MAX_LIMIT = 40.0


def sequence() -> np.ndarray:
    frames = np.zeros((COUNT, HEIGHT, WIDTH, 3), np.uint8)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    for index in range(COUNT):
        # A moving band plus fixed colour bars: motion, edges and flat fields.
        band = 60.0 + 150.0 * np.exp(-((xx - 8 - index * 8) / 12.0) ** 2)
        frames[index, :, :, 0] = np.clip(band, 0, 255)
        frames[index, :, :, 1] = np.clip(40.0 + yy * 1.8, 0, 255)
        frames[index, :, :, 2] = np.where((xx // 20) % 2 == 0, 200, 40) + index
    return frames


def main() -> int:
    if not ENCODE.is_file() or not DECODE.is_file():
        print("  skipped: preview_encode or video_probe is not built")
        return 0
    work = Path(tempfile.mkdtemp(prefix="preview_encode_"))
    frames = sequence()
    source = work / "frames.npz"
    np.savez(source, frames=frames)
    target = work / "preview.mp4"
    result = subprocess.run([str(ENCODE), "--frames", str(source), "--out", str(target),
                             "--fps", str(FPS)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"preview_encode failed:\n{result.stderr[-600:]}")
    print("  " + result.stdout.strip())
    ok = []
    size_ok = target.is_file() and target.stat().st_size > 1000
    ok.append(size_ok)
    print(f"  file: {target.stat().st_size if target.is_file() else 0} bytes -> "
          f"{'OK' if size_ok else 'FAIL'}")

    decoded_path = work / "decoded.npz"
    result = subprocess.run([str(DECODE), str(target), "--first", "0", "--count", str(COUNT),
                             "--out", str(decoded_path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"the encoded file does not decode:\n{result.stderr[-600:]}")
    header = result.stdout.strip().splitlines()[0]
    print("  " + header)
    decoded = np.load(decoded_path)["frames"]
    shape_ok = (decoded.shape[0] == COUNT and decoded.shape[1] == HEIGHT
                and decoded.shape[2] == WIDTH)
    fps_ok = abs(float(header.split("fps=")[1].split()[0]) - FPS) < 0.01
    ok.append(shape_ok and fps_ok)
    print(f"  decoded: {decoded.shape} fps={header.split('fps=')[1].split()[0]} -> "
          f"{'OK' if shape_ok and fps_ok else 'FAIL'}")

    if shape_ok:
        difference = np.abs(decoded.astype(int) - frames.astype(int))
        mean = float(difference.mean())
        worst = float(difference.max())
        pixels_ok = mean <= MEAN_LIMIT and worst <= MAX_LIMIT
        ok.append(pixels_ok)
        print(f"  pixels: mean|diff|={mean:.2f} max|diff|={worst:.0f} "
              f"(limits {MEAN_LIMIT}/{MAX_LIMIT}) -> {'OK' if pixels_ok else 'FAIL'}")
        # A YUV matrix mistake shows up as a channel bias, not as noise.
        bias = np.abs(difference.mean(axis=(0, 1, 2)) - difference.mean()).max()
        bias_ok = bias <= 3.0
        ok.append(bias_ok)
        print(f"  channel bias: {bias:.2f} (limit 3.0) -> {'OK' if bias_ok else 'FAIL'}")

    # H.264 pads the coded size to whole macroblocks; the decoder must crop it
    # back instead of refusing the stream.
    odd_size = work / "unaligned.npz"
    np.savez(odd_size, frames=frames[:, :46, :62])
    odd_mp4 = work / "unaligned.mp4"
    result = subprocess.run([str(ENCODE), "--frames", str(odd_size), "--out", str(odd_mp4)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        ok.append(False)
        print(f"  unaligned 62x46 encode failed: {result.stderr.strip()[:120]}")
    else:
        decoded_path = work / "unaligned_decoded.npz"
        result = subprocess.run([str(DECODE), str(odd_mp4), "--first", "0",
                                 "--count", str(COUNT), "--out", str(decoded_path)],
                                capture_output=True, text=True)
        unaligned_ok = result.returncode == 0
        detail = ""
        if unaligned_ok:
            decoded = np.load(decoded_path)["frames"]
            expected = frames[:, :46, :62]
            unaligned_ok = decoded.shape == expected.shape
            if unaligned_ok:
                detail = f" mean|diff|={np.abs(decoded.astype(int) - expected.astype(int)).mean():.2f}"
        ok.append(unaligned_ok)
        print(f"  unaligned 62x46 round trip: rc={result.returncode}{detail} -> "
              f"{'OK' if unaligned_ok else 'FAIL'}")

    odd = subprocess.run([str(ENCODE), "--frames", str(source), "--out",
                          str(work / "odd.mp4"), "--fps", str(FPS)], capture_output=True,
                         text=True)
    odd_source = work / "odd.npz"
    np.savez(odd_source, frames=frames[:, : HEIGHT - 1])
    rejected = subprocess.run([str(ENCODE), "--frames", str(odd_source), "--out",
                               str(work / "odd.mp4")], capture_output=True, text=True)
    guard_ok = rejected.returncode != 0 and "even" in (rejected.stderr or "")
    ok.append(guard_ok)
    print(f"  odd height rejected: rc={rejected.returncode} -> {'OK' if guard_ok else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
