"""Convert a FLAME model `.pkl` into the `.npz` the C++ `flame::Model` reads.

The C++ head model does its own linear blend skinning (the same maths as the body
model), so this bakes the FLAME constants into one archive: the template, the
shape/expression and pose blendshapes, the joint regressor, the skinning weights,
the kinematic tree, the face list, the two eyelid blend directions and the
barycentric MediaPipe landmark embedding. The FLAME `.pkl` never reaches run time;
swap the archive to swap the model version (e.g. FLAME2023 Open).

The pkl is a Python pickle of chumpy arrays; chumpy's module still refers to numpy
aliases removed in numpy>=1.24, so they are restored before the unpickling. Run it
with the export venv (it needs only numpy and scipy, which that venv has):

  python native_engine/tools/flame_to_npz.py \
      --flame E:/toyxyz_RGBMocap/models/face/smirk/FLAME2020/generic_model.pkl \
      --eyelid-dir E:/toyxyz_RGBMocap/.tmp/smirk-export/smirk-main/assets \
      --out E:/toyxyz_RGBMocap/models/face/smirk/flame2020.npz

The eyelid directions (`l_eyelid.npy`, `r_eyelid.npy`) are FLAME assets SMIRK ships;
the pkl itself does not carry them. The landmark embedding defaults to the extended
109-point file next to smirk.onnx, so the landmarks match the shipped graph.
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np

# chumpy (2019) predates numpy's removal of these aliases; define them first.
for _name, _alias in (("bool", "bool_"), ("int", "int_"), ("float", "float_"),
                      ("complex", "complex_"), ("object", "object_"),
                      ("unicode", "unicode_"), ("str", "str_")):
    if not hasattr(np, _name):
        setattr(np, _name, getattr(np, _alias))


def to_np(value):
    """Dense float ndarray from a chumpy array, a numpy array or a scipy matrix."""
    if "scipy.sparse" in str(type(value)):
        value = value.toarray()
    return np.asarray(value)


def find_eyelid_dir(explicit):
    if explicit:
        return Path(explicit)
    # SMIRK's checkout keeps them under assets/ beside the FLAME folder.
    candidates = [
        Path(os.environ.get("FLAME_EYELID_DIR", "")),
        Path(__file__).resolve().parents[2] / ".tmp" / "smirk-export" / "smirk-main" / "assets",
    ]
    for candidate in candidates:
        if candidate and (candidate / "l_eyelid.npy").is_file():
            return candidate
    raise SystemExit("eyelid directions not found: pass --eyelid-dir (it must hold "
                     "l_eyelid.npy and r_eyelid.npy)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flame", required=True, help="FLAME model .pkl")
    parser.add_argument("--out", required=True, help="output .npz")
    parser.add_argument("--eyelid-dir", default=None,
                        help="folder with l_eyelid.npy and r_eyelid.npy")
    parser.add_argument("--lmk-embedding", default=None,
                        help="landmark embedding .npz (default: the extended 109-point file "
                             "next to smirk.onnx)")
    args = parser.parse_args()

    with open(args.flame, "rb") as handle:
        model = pickle.load(handle, encoding="latin1")

    v_template = to_np(model["v_template"]).astype(np.float32)
    if v_template.ndim != 2 or v_template.shape[1] != 3:
        raise SystemExit(f"v_template has an unexpected shape {v_template.shape}")
    vertices = v_template.shape[0]

    shapedirs = to_np(model["shapedirs"]).astype(np.float32)          # V x 3 x S
    if shapedirs.shape[0] != vertices:
        raise SystemExit("shapedirs does not match v_template")
    shapes = shapedirs.shape[2]

    # posedirs is V x 3 x P; the C++ reader indexes it as [vertex][axis][basis] and
    # transposes to (P, V*3) itself, so keep the original 3-D layout.
    posedirs = to_np(model["posedirs"]).astype(np.float32)
    if posedirs.size % (vertices * 3) != 0:
        raise SystemExit(f"posedirs has an unexpected shape {posedirs.shape}")
    posedirs = posedirs.reshape(vertices, 3, -1)
    pose_basis = posedirs.shape[2]

    weights = to_np(model["weights"]).astype(np.float32)              # V x J
    joints = weights.shape[1]
    regressor = to_np(model["J_regressor"]).astype(np.float32)       # J x V (densified)
    if regressor.shape != (joints, vertices):
        raise SystemExit(f"J_regressor has an unexpected shape {regressor.shape}")

    # The pkl stores the root parent as uint32(-1); write int64 with a real -1.
    kintree = np.array(to_np(model["kintree_table"]), dtype=np.int64)
    kintree[0, 0] = -1

    faces = to_np(model["f"]).astype(np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise SystemExit(f"face list has an unexpected shape {faces.shape}")

    eyelid_dir = find_eyelid_dir(args.eyelid_dir)
    l_eyelid = np.load(eyelid_dir / "l_eyelid.npy").astype(np.float32)
    r_eyelid = np.load(eyelid_dir / "r_eyelid.npy").astype(np.float32)
    if l_eyelid.shape != (vertices, 3) or r_eyelid.shape != (vertices, 3):
        raise SystemExit("eyelid directions do not match the vertex count")

    embedding_path = args.lmk_embedding
    if embedding_path is None:
        default = Path(__file__).resolve().parents[2] / "models" / "face" / "smirk" \
            / "mediapipe_landmark_embedding_ext.npz"
        if not default.is_file():
            raise SystemExit("no landmark embedding: pass --lmk-embedding (an .npz with "
                             "lmk_face_idx and lmk_b_coords)")
        embedding_path = str(default)
    embedding = np.load(embedding_path)
    lmk_face_idx = embedding["lmk_face_idx"].astype(np.int64)
    lmk_b_coords = embedding["lmk_b_coords"].astype(np.float32)
    if lmk_b_coords.shape != (lmk_face_idx.shape[0], 3):
        raise SystemExit("landmark embedding lmk_b_coords shape is inconsistent")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        v_template=v_template,
        shapedirs=shapedirs,
        posedirs=posedirs,
        weights=weights,
        J_regressor=regressor,
        kintree_table=kintree,
        faces=faces,
        l_eyelid=l_eyelid,
        r_eyelid=r_eyelid,
        lmk_face_idx=lmk_face_idx,
        lmk_b_coords=lmk_b_coords,
    )
    print(f"wrote {out}  vertices={vertices} joints={joints} shapes={shapes} "
          f"(shape 300 + expr {shapes - 300}) faces={faces.shape[0]} "
          f"landmarks={lmk_face_idx.shape[0]} from {Path(embedding_path).name}")


if __name__ == "__main__":
    main()
