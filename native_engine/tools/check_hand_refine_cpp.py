"""Check the native HaMeR finger pass end to end.

The pass is verified structurally, not by matching the recorded rotations: HaMeR
amplifies the difference between the two video decoders (OpenCV's ffmpeg and our
Media Foundation path differ by ~2 grey levels) into tens of degrees, so the
recorded cache is not a bit-level oracle. What has to hold is that the stage
crops every valid hand, returns orthonormal rotations, keeps the identity where a
hand was unavailable, and merges exactly the finger columns into the prediction.
The angular distance to the recorded cache is printed as information.

usage: check.cmd check_hand_refine_cpp.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "hand_refine.exe"
PROJECT = ROOT / "projects" / "_native_sam_test" / "person_001"
GOLDEN = ROOT / "_legacy_python" / "projects" / "_native_sam_test" / "person_001"
LEFT, RIGHT = 22, 37


def main() -> int:
    if not EXE.is_file():
        print("  skipped: hand_refine is not built")
        return 0
    if not (PROJECT / "flow_hand_boxes.npy").is_file():
        print("  skipped: the recorded project has no hand boxes")
        return 0
    work = Path(tempfile.mkdtemp(prefix="hand_refine_"))
    copy = work / "person_001"
    shutil.copytree(PROJECT, copy)
    result = subprocess.run([str(EXE), "--project", str(copy), "--gpu"], capture_output=True,
                            text=True)
    if result.returncode != 0:
        raise SystemExit(f"hand_refine failed:\n{result.stderr[-800:]}")
    print("  " + result.stdout.strip().splitlines()[0])

    ok = []
    hands = np.load(copy / "flow_hamer_hands.npz")
    rotations = hands["rotations"]
    valid = hands["valid"]
    shape_ok = rotations.shape[:3] == (12, 2, 15) and rotations.shape[3:] == (3, 3) \
        and rotations.dtype == np.float32 and valid.shape == (12, 2) and valid.dtype == bool
    ok.append(shape_ok)
    print(f"  hands cache: rotations={rotations.shape} valid={valid.shape} -> "
          f"{'OK' if shape_ok else 'FAIL'}")

    golden = GOLDEN / "flow_hamer_hands.npz"
    if golden.is_file():
        reference = np.load(golden)
        mask_ok = bool(np.array_equal(valid, reference["valid"]))
        ok.append(mask_ok)
        print(f"  valid mask matches the recorded pass: {mask_ok} "
              f"({int(valid.sum())} of {valid.size} hand frames)")
    else:
        # The recorded cache lives beside the reference tree, which a deployment need not
        # carry; the structural assertions below stand on their own.
        print("  the recorded pass is not in this tree: the mask was not compared")

    gram = np.einsum("...ji,...jk->...ik", rotations, rotations)
    residual = float(np.abs(gram - np.eye(3)).max())
    determinant = float(np.linalg.det(rotations).min())
    orthonormal = residual <= 1e-5 and determinant > 0.999
    ok.append(orthonormal)
    print(f"  rotations on SO(3): max|R^T R - I|={residual:.2e} min det={determinant:.6f} -> "
          f"{'OK' if orthonormal else 'FAIL'}")

    identity = np.abs(rotations[~valid] - np.eye(3)).max() if (~valid).any() else 0.0
    identity_ok = float(identity) <= 1e-6
    ok.append(identity_ok)
    print(f"  unavailable crops keep the identity: max|diff|={identity:.2e} -> "
          f"{'OK' if identity_ok else 'FAIL'}")

    prediction = np.load(PROJECT / "flow_prediction.npz")
    merged = np.load(copy / "flow_hamer_prediction.npz")
    keys_ok = ("local_joints_positions" not in merged.files
               and set(merged.files).issuperset({"rot6d", "trans", "shapes", "root_rot6d",
                                                 "foot_contacts"}))
    ok.append(keys_ok)
    print(f"  merged artifact keys: {len(merged.files)} -> {'OK' if keys_ok else 'FAIL'}")

    untouched = all(float(np.abs(merged[name] - prediction[name]).max()) == 0.0
                    for name in ("trans", "shapes", "root_rot6d", "foot_contacts")
                    if name in prediction.files and name in merged.files)
    ok.append(untouched)
    print(f"  body channels untouched: {untouched} -> {'OK' if untouched else 'FAIL'}")

    difference = np.abs(merged["rot6d"] - prediction["rot6d"])
    body = difference[0][:, :LEFT]
    body_ok = float(body.max()) == 0.0
    ok.append(body_ok)
    print(f"  body columns unchanged: max|diff|={body.max():.2e} -> {'OK' if body_ok else 'FAIL'}")

    merged_ok = True
    for side, offset in ((0, LEFT), (1, RIGHT)):
        rows = np.flatnonzero(valid[:, side])
        if not len(rows):
            continue
        expected = rotations[rows, side, :, :, :2].reshape(len(rows), 15, 6)
        got = merged["rot6d"][0][rows][:, offset:offset + 15]
        error = float(np.abs(got - expected).max())
        merged_ok = merged_ok and error <= 1e-6
        print(f"  side {side}: {len(rows)} frames merged into rot6d[{offset}:{offset + 15}] "
              f"max|diff|={error:.2e}")
    ok.append(merged_ok)

    if golden.is_file():
        product = np.einsum("...ji,...jk->...ik", rotations, reference["rotations"])
        angle = np.degrees(np.arccos(np.clip((np.trace(product, axis1=-2, axis2=-1) - 1) / 2,
                                             -1, 1)))
        print(f"  against the recorded cache: mean={angle.mean():.1f} deg max={angle.max():.1f} deg "
              f"(the two decoders differ by ~2 grey levels; informational)")
        plausible = angle.mean() <= 45.0
        ok.append(plausible)
        print(f"  still in the same pose family: mean<=45 deg -> {'OK' if plausible else 'FAIL'}")
    else:
        print("  the recorded pass is not in this tree: the pose family was not compared")

    # A take is one window of the shared clip: its boxes hold only the window while
    # the clip beside them is still the whole video, so the stage must skip to it.
    begin, end = 3, 9
    take = work / "take"
    shutil.copytree(PROJECT, take)
    boxes = np.load(PROJECT / "flow_hand_boxes.npy")
    np.save(take / "flow_hand_boxes.npy", boxes[begin:end])
    state = json.loads((take / "project.json").read_text(encoding="utf-8"))
    state["person_frames"] = [begin, end]
    (take / "project.json").write_text(json.dumps(state), encoding="utf-8")
    result = subprocess.run([str(EXE), "--project", str(take), "--gpu"], capture_output=True,
                            text=True)
    window_ok = result.returncode == 0
    if window_ok:
        # Only the boxes and the window are synthetic here, so the prediction keeps
        # its full length and the stage fills the first `end - begin` rows. The
        # smoothing run is shorter inside a take, so the window's first and last
        # frame legitimately differ from the full pass; the interior must not.
        window = np.load(take / "flow_hamer_prediction.npz")
        window_ok = np.load(take / "flow_hamer_hands.npz")["valid"].shape == (end - begin, 2)
        interior = np.abs(window["rot6d"][0][1:end - begin - 1, LEFT:] -
                          merged["rot6d"][0][begin + 1:end - 1, LEFT:])
        window_ok = window_ok and float(interior.max()) <= 0.12
    print(f"  take window [{begin},{end}) of the same clip: {'OK' if window_ok else 'FAIL'}"
          + ("" if result.returncode == 0 else f"\n{result.stderr[-400:]}"))
    ok.append(window_ok)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
