"""Check the native C++ FLAME forward against SMIRK's PyTorch FLAME forward.

Runs both on the same random coefficients and compares the skinned vertices and the
MediaPipe landmarks element-wise. This is the parity gate for src/flame.cpp: the
skinning must match FLAME's lbs.py (which the C++ body model already mirrors) and
the eyelid blend and landmark sampling must match FLAME.forward.

Prerequisites (built once, then reused):
  * the model archive from the converter:
      python native_engine/tools/flame_to_npz.py --flame <FLAME.pkl> --out <flame.npz> ...
  * the flame_forward binary (cmake --build <build> --target flame_forward)

Run with the export venv (it has torch and the SMIRK checkout on sys.path):

  .tmp/smirk-export/.venv/Scripts/python.exe native_engine/tools/check_flame_cpp.py \
      --forward native_engine/build_gpu/flame_forward.exe \
      --model   E:/toyxyz_RGBMocap/models/face/smirk/flame2020.npz \
      --flame-pkl E:/toyxyz_RGBMocap/models/face/smirk/FLAME2020/generic_model.pkl \
      --smirk-src E:/toyxyz_RGBMocap/.tmp/smirk-export/smirk-main \
      --lmk-embedding E:/toyxyz_RGBMocap/models/face/smirk/mediapipe_landmark_embedding_ext.npz \
      --workdir E:/toyxyz_RGBMocap/.tmp/flame-check
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def load_reference_flame(flame_pkl, smirk_src, shapes, lmk_embedding):
    import torch

    smirk_src = Path(smirk_src).resolve()
    if str(smirk_src) not in sys.path:
        sys.path.insert(0, str(smirk_src))
    # FLAME.py resolves its asset files relative to the working directory.
    cwd = os.getcwd()
    os.chdir(smirk_src)
    try:
        from src.FLAME.FLAME import FLAME

        flame = FLAME(flame_model_path=str(flame_pkl), n_shape=300, n_exp=shapes - 300)
    finally:
        os.chdir(cwd)
    flame.eval()

    # Use the same landmark embedding as the native model, so landmarks compare.
    embedding = np.load(lmk_embedding)
    faces = torch.from_numpy(embedding["lmk_face_idx"].astype(np.int64))
    bary = torch.from_numpy(embedding["lmk_b_coords"].astype(np.float32))
    flame._buffers["mp_lmk_faces_idx"] = faces
    flame._buffers["mp_lmk_bary_coords"] = bary
    return flame, torch


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forward", required=True, help="flame_forward executable")
    parser.add_argument("--model", required=True, help="FLAME model .npz (flame_to_npz.py output)")
    parser.add_argument("--flame-pkl", required=True, help="the FLAME .pkl the model was built from")
    parser.add_argument("--smirk-src", required=True, help="SMIRK checkout with src/FLAME")
    parser.add_argument("--lmk-embedding", required=True, help="embedding .npz baked into the model")
    parser.add_argument("--workdir", default=None, help="folder for the coefficient/output .npz")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tol", type=float, default=5e-4)
    args = parser.parse_args()

    model = np.load(args.model)
    shapes = int(model["shapedirs"].shape[2])
    joints = int(model["weights"].shape[1])
    flame, torch = load_reference_flame(args.flame_pkl, args.smirk_src, shapes, args.lmk_embedding)

    rng = np.random.RandomState(args.seed)
    frames = args.frames
    betas = rng.normal(0.0, 0.4, (frames, shapes)).astype(np.float32)
    # FLAME full_pose order is [global, neck, jaw, eye, eye]; keep neck and eyes at
    # zero so they match FLAME.forward's fixed default (which our pose also zeroes).
    pose = np.zeros((frames, joints, 3), dtype=np.float32)
    pose[:, 0, :] = rng.uniform(-0.5, 0.5, (frames, 3))
    pose[:, 2, :] = rng.uniform(-0.3, 0.3, (frames, 3))
    eyelid = rng.uniform(0.0, 1.0, (frames, 2)).astype(np.float32)

    with torch.no_grad():
        params = {
            "shape_params": torch.from_numpy(betas[:, :300]),
            "expression_params": torch.from_numpy(betas[:, 300:]),
            "pose_params": torch.from_numpy(pose[:, 0, :]),
            "jaw_params": torch.from_numpy(pose[:, 2, :]),
            "eyelid_params": torch.from_numpy(eyelid),
        }
        reference = flame.forward(params)
    ref_vertices = reference["vertices"].numpy()
    ref_landmarks = reference["landmarks_mp"].numpy()

    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="flame-check-"))
    workdir.mkdir(parents=True, exist_ok=True)
    coeff_path = workdir / "coeff.npz"
    out_path = workdir / "native.npz"
    np.savez(coeff_path, betas=betas, pose=pose, eyelid=eyelid)

    result = subprocess.run([args.forward, "--model", args.model, "--coeff", str(coeff_path),
                             "--out", str(out_path)], capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit("flame_forward failed")
    native = np.load(out_path)
    native_vertices = native["vertices"]
    native_landmarks = native["landmarks"]

    vertex_diff = float(np.abs(native_vertices - ref_vertices).max())
    landmark_diff = float(np.abs(native_landmarks - ref_landmarks).max())
    print(f"frames={frames} vertices={native_vertices.shape[1]} "
          f"landmarks={native_landmarks.shape[1]}")
    print(f"vertices  max abs diff {vertex_diff:.3e}  (tol {args.tol:.0e})")
    print(f"landmarks max abs diff {landmark_diff:.3e}  (tol {args.tol:.0e})")
    if result.stdout.strip():
        print("flame_forward:", result.stdout.strip())

    # A zero-pose zero-beta frame must reproduce the template (identity skinning,
    # zero blendshapes, zero eyelid), the sanity floor for the whole path.
    zero = workdir / "zero.npz"
    np.savez(zero, betas=np.zeros((1, shapes), np.float32),
             pose=np.zeros((1, joints, 3), np.float32), eyelid=np.zeros((1, 2), np.float32))
    zero_out = workdir / "zero_out.npz"
    subprocess.run([args.forward, "--model", args.model, "--coeff", str(zero),
                    "--out", str(zero_out)], check=True, capture_output=True)
    zero_vertices = np.load(zero_out)["vertices"][0]
    template_diff = float(np.abs(zero_vertices - model["v_template"]).max())
    print(f"rest pose vs v_template max abs diff {template_diff:.3e}")

    if vertex_diff > args.tol or landmark_diff > args.tol or template_diff > args.tol:
        raise SystemExit("FLAME parity check FAILED")
    print("FLAME parity OK")


if __name__ == "__main__":
    main()
