"""Export the SMIRK encoder and FLAME as one ONNX graph (export-time PyTorch only).

Runtime never sees PyTorch: the graph takes a face crop and returns the points and
parameters the C++ face stage consumes. The FLAME linear model, the eyelid
displacement directions and the MediaPipe landmark embedding are baked in as
constants, so inference needs neither PyTorch nor PyTorch3D (the renderer is only
used for training).

Graph input:  cropped face, 1x3x224x224 RGB in 0..1 (SMIRK's own preprocessing).
Graph output:
  lmk     1x109x3   MediaPipe-topology points on the FLAME surface, in FLAME's
                    own frame (order: the sidecar json written next to the model)
  eyelid  1x2       0..1, [left, right]
  jaw     1x3       [open, x, z], open already relu'd
  pose    1x3       global head rotation, axis-angle radians
  cam     1x3       orthographic camera scale/translation

The 109th..108th points are the four MediaPipe indices the shipped embedding lacks
(forehead 10, chin 152, cheeks 234/454), embedded here by nearest-triangle
projection of MediaPipe's canonical template onto the FLAME template.

Usage (from the repository root, with the export venv's python):

  python native_engine/tools/smirk_export.py \
      --smirk-src E:/toyxyz_RGBMocap/.tmp/smirk-export/smirk-main \
      --checkpoint E:/toyxyz_RGBMocap/models/face/smirk/SMIRK_em1.pt \
      --flame E:/toyxyz_RGBMocap/models/face/smirk/FLAME2020/generic_model.pkl \
      --out E:/toyxyz_RGBMocap/models/face/smirk/smirk.onnx

The four extra embeddings are written next to the checkpoint as
mediapipe_landmark_embedding_ext.npz unless --no-extend is given.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def load_encoder(smirk_src, checkpoint):
    import timm
    import torch

    # The checkpoint carries every weight; skip timm's pretrained download.
    original_create = timm.create_model

    def create(backbone_name, pretrained=True, **kwargs):
        return original_create(backbone_name, pretrained=False, **kwargs)

    timm.create_model = create
    sys.path.insert(0, str(smirk_src))
    from src.smirk_encoder import SmirkEncoder

    encoder = SmirkEncoder()
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if any(k.startswith("smirk_encoder.") for k in state):
        state = {k.replace("smirk_encoder.", ""): v for k, v in state.items()
                 if k.startswith("smirk_encoder.")}
    encoder.load_state_dict(state)
    encoder.eval()
    return encoder


def load_flame(smirk_src, flame_path):
    import torch
    from src.FLAME.FLAME import FLAME

    # FLAME.py resolves its asset files relative to the working directory.
    cwd = os.getcwd()
    os.chdir(smirk_src)
    try:
        flame = FLAME(flame_model_path=str(flame_path))
    finally:
        os.chdir(cwd)
    flame.eval()
    return flame


def nearest_triangle_embedding(template_vertices, faces, targets):
    """Barycentric embedding of arbitrary points onto a mesh, by nearest triangle."""
    tris = template_vertices[faces]              # F x 3 x 3
    idx = np.zeros((len(targets),), dtype=np.int64)
    bary = np.zeros((len(targets), 3), dtype=np.float64)
    dist = np.zeros((len(targets),), dtype=np.float64)
    for n, point in enumerate(targets):
        a = tris[:, 0]
        b = tris[:, 1]
        c = tris[:, 2]
        ab = b - a
        ac = c - a
        ap = point[None, :] - a
        d00 = np.einsum("ij,ij->i", ab, ab)
        d01 = np.einsum("ij,ij->i", ab, ac)
        d11 = np.einsum("ij,ij->i", ac, ac)
        d20 = np.einsum("ij,ij->i", ap, ab)
        d21 = np.einsum("ij,ij->i", ap, ac)
        denom = d00 * d11 - d01 * d01
        safe = np.abs(denom) > 1e-20
        v = np.zeros_like(denom)
        w = np.zeros_like(denom)
        v[safe] = (d11[safe] * d20[safe] - d01[safe] * d21[safe]) / denom[safe]
        w[safe] = (d00[safe] * d21[safe] - d01[safe] * d20[safe]) / denom[safe]
        # Clamp the barycentric coordinates to the triangle (projection to its plane).
        v = np.clip(v, 0.0, 1.0)
        w = np.clip(w, 0.0, 1.0)
        over = v + w > 1.0
        scale = np.where(over, 1.0 / np.maximum(v + w, 1e-20), 1.0)
        v = v * scale
        w = w * scale
        closest = a + ab * v[:, None] + ac * w[:, None]
        d2 = np.einsum("ij,ij->i", closest - point[None, :], closest - point[None, :])
        best = int(np.argmin(d2))
        idx[n] = best
        bary[n] = [1.0 - v[best] - w[best], v[best], w[best]]
        dist[n] = float(np.sqrt(d2[best]))
    return idx, bary, dist


def canonical_mediapipe_points(indices, obj_path=None):
    """MediaPipe's canonical face template (468 vertices), for the given indices.

    Read from `obj_path`, else $SMIRK_CANONICAL_OBJ, else the mediapipe package's own
    copy. The template ships in this repository at models/face/canonical_face_model.obj,
    so mediapipe need not be installed for the export."""
    path = obj_path or os.environ.get("SMIRK_CANONICAL_OBJ")
    if path is None:
        try:
            import mediapipe
        except ImportError:
            raise SystemExit("canonical_face_model.obj not found: pass --canonical-obj, "
                             "set SMIRK_CANONICAL_OBJ, or install mediapipe")
        for candidate in Path(mediapipe.__file__).parent.rglob("canonical_face_model.obj"):
            path = candidate
            break
        if path is None:
            raise SystemExit("canonical_face_model.obj not found in the mediapipe package")
    vertices = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
    vertices = np.asarray(vertices, dtype=np.float64)
    return vertices[np.asarray(indices, dtype=np.int64)]


def umeyama(source, target):
    """Similarity transform (R, s, t) with source @ R.T * s + t ~= target."""
    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)
    xs = source - mu_s
    xt = target - mu_t
    cov = xt.T @ xs / len(source)
    u, d, vt = np.linalg.svd(cov)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1.0
    rot = u @ np.diag(sign) @ vt
    var = (xs ** 2).sum() / len(source)
    scale = float((d * sign).sum() / max(var, 1e-20))
    trans = mu_t - scale * (rot @ mu_s)
    return rot, scale, trans


def extend_embedding(smirk_src, flame, out_path, canonical_obj=None):
    """Append the four missing skin points (10, 152, 234, 454) to the shipped embedding."""
    shipped = np.load(Path(smirk_src) / "assets" / "mediapipe_landmark_embedding"
                      / "mediapipe_landmark_embedding.npz")
    face_idx = shipped["lmk_face_idx"].astype(np.int64)
    bary = shipped["lmk_b_coords"].astype(np.float64)
    indices = shipped["landmark_indices"].astype(np.int64)

    extra_indices = np.asarray([10, 152, 234, 454], dtype=np.int64)
    template = flame.v_template.detach().cpu().numpy().astype(np.float64)
    faces = flame.faces_tensor.detach().cpu().numpy().astype(np.int64)
    flame_span = float((template.max(axis=0) - template.min(axis=0)).max())

    # The shipped embedding pairs each shared MediaPipe template point with a
    # point on the FLAME template; fit canonical->FLAME from those 105 pairs.
    tris = faces[face_idx]
    surface = np.einsum("lfi,lf->li", template[tris], bary)
    shared = canonical_mediapipe_points(indices, canonical_obj)
    rot, scale, trans = umeyama(shared, surface)
    fit_error = np.abs((shared @ rot.T) * scale + trans - surface).max()

    targets = canonical_mediapipe_points(extra_indices, canonical_obj)
    targets = (targets @ rot.T) * scale + trans
    idx, coords, dist = nearest_triangle_embedding(template, faces, targets)

    merged_idx = np.concatenate([face_idx, idx])
    merged_bary = np.concatenate([bary, coords])
    merged_indices = np.concatenate([indices, extra_indices])
    sidecar = {
        "indices": merged_indices.tolist(),
        "note": "MediaPipe vertex index of each lmk row, in output order",
        "extra_projection_distance": [round(float(d), 6) for d in dist],
        "shared_fit_error": round(float(fit_error), 6),
        "flame_span": round(flame_span, 6),
    }
    np.savez(out_path, lmk_face_idx=merged_idx.astype(np.uint32),
             lmk_b_coords=merged_bary, landmark_indices=merged_indices.astype(np.int64))
    return merged_indices, sidecar, dist


def build_graph(encoder, flame, embedding_path):
    import torch
    import torch.nn as nn
    from src.FLAME.lbs import lbs

    embedding = np.load(embedding_path)
    face_idx = torch.from_numpy(embedding["lmk_face_idx"].astype(np.int64))
    bary = torch.from_numpy(embedding["lmk_b_coords"].astype(np.float32))

    class Graph(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            for name in ("v_template", "shapedirs", "posedirs", "J_regressor",
                         "parents", "lbs_weights", "faces_tensor",
                         "l_eyelid", "r_eyelid"):
                self.register_buffer("flame_" + name, getattr(flame, name))
            self.register_buffer("lmk_face_idx", face_idx)
            self.register_buffer("lmk_bary", bary)
            self.register_buffer("neutral_pose", torch.zeros(1, 3))
            self.register_buffer("neutral_eye", torch.zeros(1, 6))

        def forward(self, img):
            outputs = self.encoder(img)
            betas = torch.cat([outputs["shape_params"], outputs["expression_params"]], dim=1)
            full_pose = torch.cat([outputs["pose_params"], self.neutral_pose,
                                   outputs["jaw_params"], self.neutral_eye], dim=1)
            template = self.flame_v_template.unsqueeze(0).expand(img.shape[0], -1, -1)
            vertices, _ = lbs(betas, full_pose, template, self.flame_shapedirs,
                              self.flame_posedirs, self.flame_J_regressor,
                              self.flame_parents, self.flame_lbs_weights)
            eyelid = outputs["eyelid_params"]
            vertices = vertices + self.flame_r_eyelid * eyelid[:, 1:2, None]
            vertices = vertices + self.flame_l_eyelid * eyelid[:, 0:1, None]
            tris = torch.index_select(self.flame_faces_tensor, 0, self.lmk_face_idx)
            sampled = vertices[:, tris, :]                      # B x L x 3 x 3
            lmk = torch.einsum("blfi,lf->bli", sampled, self.lmk_bary)
            # betas and the full 15-DOF pose are the raw FLAME coefficients the native
            # head forward consumes; exposing them lets the C++ stage write flame_coeff.npz.
            return (lmk, eyelid, outputs["jaw_params"], outputs["pose_params"],
                    outputs["cam"], betas, full_pose)

    return Graph().eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smirk-src", required=True, help="SMIRK checkout with src/ and assets/")
    parser.add_argument("--checkpoint", required=True, help="SMIRK_em1.pt")
    parser.add_argument("--flame", default=None,
                        help="FLAME2020 generic_model.pkl (default <src>/assets/FLAME2020/generic_model.pkl)")
    parser.add_argument("--out", required=True, help="output .onnx")
    parser.add_argument("--sidecar", default=None,
                        help="landmark index sidecar json (default <out>.lmk.json)")
    parser.add_argument("--embedding-out", default=None,
                        help="extended embedding npz (default next to the checkpoint)")
    parser.add_argument("--canonical-obj", default=None,
                        help="MediaPipe canonical_face_model.obj (default: this repo's "
                             "models/face/canonical_face_model.obj, else the mediapipe package)")
    parser.add_argument("--no-extend", action="store_true",
                        help="keep the shipped 105-point embedding")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import torch

    smirk_src = Path(args.smirk_src).resolve()
    flame_path = args.flame or (smirk_src / "assets" / "FLAME2020" / "generic_model.pkl")
    out = Path(args.out)
    sidecar_path = Path(args.sidecar or (str(out) + ".lmk.json"))
    embedding_out = Path(args.embedding_out or
                         (Path(args.checkpoint).parent / "mediapipe_landmark_embedding_ext.npz"))

    smoke_src = Path(__file__).resolve().parents[2]   # the repository root
    canonical_obj = args.canonical_obj or str(smoke_src / "models" / "face" /
                                              "canonical_face_model.obj")
    if not Path(canonical_obj).is_file():
        canonical_obj = None   # fall back to the mediapipe package

    encoder = load_encoder(smirk_src, args.checkpoint)
    flame = load_flame(smirk_src, flame_path)

    if args.no_extend:
        embedding_path = smirk_src / "assets" / "mediapipe_landmark_embedding" \
            / "mediapipe_landmark_embedding.npz"
        shipped = np.load(embedding_path)
        sidecar = {"indices": shipped["landmark_indices"].tolist(),
                   "note": "MediaPipe vertex index of each lmk row, in output order"}
    else:
        indices, sidecar, dist = extend_embedding(smirk_src, flame, embedding_out, canonical_obj)
        embedding_path = embedding_out
        print("extra embeddings projected at distance", sidecar["extra_projection_distance"])
        if float(np.max(dist)) > 0.25 * sidecar["flame_span"]:
            print("warning: an extra landmark projected far from the FLAME surface")

    graph = build_graph(encoder, flame, embedding_path)

    # Parity with the reference FLAME forward, then ONNX export, then ORT parity.
    rng = np.random.RandomState(0)
    sample = torch.from_numpy(rng.uniform(0.0, 1.0, (1, 3, 224, 224)).astype(np.float32))
    with torch.no_grad():
        reference = graph(sample)
        outputs = encoder(sample)
        flames = flame.forward(outputs)
    diff = float((reference[0] - flames["landmarks_mp"]).abs().max()) if args.no_extend \
        else float((reference[0][:, :105] - flames["landmarks_mp"]).abs().max())
    print(f"landmark parity vs FLAME.forward: max abs diff {diff:.2e}")
    if not (diff < 1e-5):
        raise SystemExit("landmark parity failed")

    names = ["lmk", "eyelid", "jaw", "pose", "cam", "betas", "flame_pose"]
    torch.onnx.export(
        graph, (sample,), str(out),
        input_names=["image"], output_names=names,
        opset_version=args.opset, do_constant_folding=True,
    )
    sidecar_path.write_text(json.dumps(sidecar, indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) and {sidecar_path}")

    import onnxruntime as ort
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    feeds = {session.get_inputs()[0].name: sample.numpy()}
    got = session.run(None, feeds)
    for name, a, b in zip(names, reference, got):
        print(f"onnx parity {name}: max abs diff {float(np.abs(a.numpy() - b).max()):.2e}")


if __name__ == "__main__":
    main()
