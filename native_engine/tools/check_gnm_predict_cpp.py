"""Check the GNM prediction geometry probes against numpy/scipy references.

Holds `gnm::roi_from_box`, `gnm::extract_roi` and `gnm::rotation_matrices_to_rotvec`
to the reference Python (`Rectangle.set_aspect_ratio` + `expand`, OpenCV
`warpAffine` bilinear sampling that was measured against cv2 to rounding, and
scipy `Rotation.as_rotvec`).

usage: check.cmd check_gnm_predict_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
def _find_executable(name: str):
    for folder in (ROOT / "native_engine" / "build_gpu" / "Release",
                   ROOT / "native_engine" / "build_gpu"):
        for candidate in (folder / (name + ".exe"), folder / name):
            if candidate.is_file():
                return candidate
    return None


EXE = _find_executable("gnm_predict_probe")


def set_aspect(box, aspect):
    left, top, w, h = box
    new_h1 = w / aspect
    area1 = w * new_h1
    new_w2 = h * aspect
    area2 = new_w2 * h
    nw, nh = (w, new_h1) if area2 < area1 else (new_w2, h)
    cx, cy = left + w / 2, top + h / 2
    return [cx - nw / 2, cy - nh / 2, nw, nh]


def expand(box, factor):
    left, top, w, h = box
    cx, cy = left + w / 2, top + h / 2
    return [cx - w * (1 + factor) / 2, cy - h * (1 + factor) / 2,
            w * (1 + factor), h * (1 + factor)]


def reference_crop(image, source, dest_w, dest_h, border):
    height, width = image.shape[:2]
    left, top, w, h = source
    out = np.zeros((dest_h, dest_w, 3), dtype=np.uint8)
    sx, sy = w / dest_w, h / dest_h

    def at(x, y, ch):
        if border == "replicate":
            x = min(max(x, 0), width - 1)
            y = min(max(y, 0), height - 1)
        elif x < 0 or x >= width or y < 0 or y >= height:
            return 0.0
        return float(image[y, x, 2 - ch])  # BGR -> RGB

    for row in range(dest_h):
        yy = top + row * sy
        y0 = int(np.floor(yy))
        fy = yy - y0
        for col in range(dest_w):
            xx = left + col * sx
            x0 = int(np.floor(xx))
            fx = xx - x0
            for ch in range(3):
                v = ((at(x0, y0, ch) * (1 - fx) + at(x0 + 1, y0, ch) * fx) * (1 - fy) +
                     (at(x0, y0 + 1, ch) * (1 - fx) + at(x0 + 1, y0 + 1, ch) * fx) * fy)
                out[row, col, ch] = int(np.clip(np.floor(v + 0.5), 0, 255))
    return out


def main() -> int:
    if EXE is None:
        print("  skipped: gnm_predict_probe is not built")
        return 0
    ok = True
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as room:
        folder = Path(room)
        image = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        image_path = folder / "image.npy"
        np.save(image_path, image)
        cases = [
            ([(3.4, 5.2, 19.3, 21.7)], 448, 0.2, "constant"),
            ([(-4.3, -2.1, 30.5, 14.2)], 252, 0.2, "replicate"),
            ([(20.0, 10.0, 9.0, 9.0)], 64, 0.0, "replicate"),
        ]
        for index, (box, dest, expansion, border) in enumerate(cases):
            box = box[0]
            args = [str(EXE), "--image", str(image_path),
                    "--box", ",".join(f"{v:.6f}" for v in box),
                    "--dest", f"{dest}x{dest}", f"--expansion={expansion}",
                    "--border", border, "--out", str(folder / f"out{index}.npz")]
            # option() takes the next argv, so use the two-token form
            args = [str(EXE), "--image", str(image_path),
                    "--box", ",".join(f"{v:.6f}" for v in box),
                    "--dest", f"{dest}x{dest}", "--expansion", str(expansion),
                    "--border", border, "--out", str(folder / f"out{index}.npz")]
            result = subprocess.run(args, capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit("gnm_predict_probe failed: " + result.stderr.strip())
            report = json.loads(result.stdout)
            source_ref = expand(set_aspect(box, 1.0), expansion)
            roi_error = max(abs(a - b) for a, b in zip(report["roi"], source_ref))
            with np.load(folder / f"out{index}.npz") as out:
                crop = out["crop"].copy()
            want = reference_crop(image, source_ref, dest, dest, border)
            crop_error = int(np.abs(crop.astype(int) - want.astype(int)).max())
            good = roi_error < 1e-5 and crop_error == 0
            ok &= good
            print(f"  case {index} ({border}, dest {dest}): roi err {roi_error:.2e}, "
                  f"crop max err {crop_error} -> {'OK' if good else 'FAIL'}")

        # Rotation matrices -> rotvec, matching scipy's convention.
        rots = [
            [(0.0, 0.0, 0.0), (0.3, -0.2, 0.1), (1.0, 0.0, 0.0), (0.001, -0.002, 0.003)],
            [(2.9, 0.0, 0.0), (0.0, 3.0, 0.0), (np.pi, 0.0, 0.0),
             (2.2, 1.4, -0.9)],
        ]
        for group in rots:
            matrices = Rotation.from_rotvec(np.asarray(group, dtype=np.float64)).as_matrix()
            want = Rotation.from_matrix(matrices).as_rotvec()
            text = ",".join(f"{v:.8f}" for v in matrices.reshape(-1))
            result = subprocess.run([str(EXE), "--rotvec", text],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit("gnm_predict_probe failed: " + result.stderr.strip())
            got = np.asarray(json.loads(result.stdout)["rotvec"]).reshape(4, 3)
            # 180-degree rotations can come back with the opposite axis sign.
            direct = np.abs(got - want).max()
            flipped = np.abs(got + want).max()
            error = min(direct, flipped)
            good = error < 1e-5
            ok &= good
            print(f"  rotvec group: max err {error:.2e} -> {'OK' if good else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
