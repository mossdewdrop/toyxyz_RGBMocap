# GNM Head integration

Google's **GNM** (Generative aNthropometric Model, Apache-2.0, release of
2026-12-17) is a parametric head model plus a monocular inference suite. This
note records the analysis of how it fits the native engine, the model
conversion, and the landed inference path.

Weights (3.4 GB, SHA-256 verified against each repo's `checksums.sha256`) live
in `U:\GNM\weights`; the converted ONNX graphs live beside the app's other face
graphs, `<root>/models/graphs/face/gnm/` (U:\GNM\weights is the upstream
source; nothing at run time reads it).

| File under `models/graphs/face/gnm` | What | Size |
|---|---|---|
| `gmr_head.onnx` + `.data` | GMR mesh regressor, image-only signature, ONNX | 1.87 GB |
| `gmr_head_camera.onnx` + `.data` | GMR mesh regressor, camera-intrinsics signature (`inference_with_camera_to_image`), ONNX | 1.87 GB |
| `glr_head_small.onnx` | GLR landmark model, Edge-XXS, ONNX | 33 MB |
| `glr_head_large.onnx` + `.data` | GLR landmark model, ViT-L, ONNX | 1.59 GB |
| `gnm_openxr_mapper.onnx` | 383 → 68 OpenXR expression mapper, ONNX | 2.7 MB |
| `gnm_head.npz` | GNM Head v4 shape model (for the C++ refinement) | 54 MB |
| `glr_meta.json` | GLR metadata carrying the 729 `landmark_indices` (model vertex per landmark) | 74 KB |

The shape model (`U:\GNM\weights\shape\v4_0\gnm_head.npz` and
`gnm_openxr_head.npz`) is used by `gnm_forward`, `gnm_openxr_*` and the
checks; the checks read `GNM_WEIGHTS` (default `U:/GNM/weights`).

## 1. Model structure

- Vertices: 17 821 (skin 12 466, eyes, teeth/gums, tongue), 35 324 triangles,
  metres, **+x = subject's left, +y = up, +z = forward**; interocular distance of
  the template is 0.0617 m.
- Skeleton: **4 joints** `neck -> head -> {left_eye, right_eye}`, linear blend
  skinning over those joints plus a linear pose-corrective regressor
  (36 features = 4 joints × 9 rotation-matrix entries, 53 463 outputs).
- Expression is a **blendshape (linear displacement) basis, not a bone rig**:
  `gnm_head` has 383 PCA components (100 left eye + 100 right eye + 150 lower
  face + 32 tongue + 1 iris); `gnm_openxr_head` has the same 383-space
  re-expressed as **68 semantic channels** named after the OpenXR
  `XR_ANDROID_face_tracking` blendshapes (63 facial + 5 tongue).
- `skeletal_pca_mapping` (when present) is a statistical identity-sampling
  matrix (`c = z @ W`), not a bone mapping.
- Forward (`gnm/shape/gnm_common.py`, `gnm_xnp.GNM.__call__`): bind pose =
  template + identity basis + expression basis; joints = template joints +
  identity basis; pose correctives linear in `(R - I)`; then FK + LBS with
  world-aligned axis-angle rotations and root translation.
- GMR's `rotations` carry the camera-convention flip: the template is y-up and
  z-toward-the-camera, the model output frame is OpenCV camera (y down,
  z away), which shows up as a ~180° rotation about x on the `neck` joint.
  This is the model's own convention — the official `GMRModel` produces the
  same values — and it matters for consumers that read the joints directly.

## 2. Inference suite (GNM Prediction)

Four composable stages. GLR, GMR and the mapper run in C++ (section 4); the
JAX Fitter is replaced by the C++ `gnm::refine_landmarks` / `refine_temporal` /
`refine_calibration` (section 4).

1. **GLR** — 2D landmarks. TFLite ViT, input `[1, 448, 448, 3]` uint8 RGB
   crop (ROI `expansion_factor` 0.2, constant padding), outputs 729 landmark
   pixel coordinates + per-point variance. `vit_large` 1.59 GB, `edge_xxs`
   33 MB. Keypoints correspond to 729 GNM vertex indices in `metadata.json`.
2. **GMR** — feed-forward 3D parameters. TFLite ViT, input
   `[1, 252, 252, 3]` uint8 crop (expansion 0.2, replicate padding), optional
   `camera_to_image` `[1, 3, 3]`; outputs `identity` (253), `expression` (383),
   `rotations.rotmats` (4 × 3 × 3), `translation.camera` (3, metres).
   `signature="inference"` is the one ported.
3. **Fitter** — JAX least-squares refinement against 2D landmarks (priors,
   collision, temporal terms, shared identity over video). Heavy JAX/XLA
   dependency; replaced in the engine by the C++ refinement modules below.
4. **OpenXR Mapper** — 383 expression → 68 OpenXR weights in `[0, 1]`.
   82 operators (strided slices partitioning the 383 input, branch MLPs with
   LayerNorm/GELU, concat, logistic); all standard TFLite builtins. The
   `eyes_look_*` channels are masked to 0 by the mapper; gaze comes from the
   two eye joint rotations (`EyeLookConverter`, ported as `fill_eye_look`).
   `OpenXRConversion.openxr_to_pca` (68 → 383) is a closed-form regularized
   least squares between the two GNM bases (no model file needed).

Real-time budget: the mapper itself is 0.06 ms on CPU (model card); the cost is
GLR/GMR ViT-L (~1.6–1.9 GB fp32). On the 4090 the whole face stage runs at
tens of milliseconds per frame after the model load (measured: 12 frames in
4.0 s wall including session load, 3.0 s of that load).

## 3. Model conversion (TFLite → ONNX)

TensorFlow / TFLite is not a dependency of this project, so the three TFLite
graphs were translated to ONNX on the 4090 server with a small explicit
translator, `U:\GNM\tools\tflite2onnx_gnm.py` (Python 3.10 venv with the
`tflite` schema bindings, `onnx`, `ai-edge-litert` for the reference; see
`gnm/README` in `U:\GNM\tools`). Notes:

- Large models (>1 GiB) store their weights as *packed* TFLite buffers:
  `Buffer.offset/size` are file offsets and `DataLength` is empty. The
  translator reads both layouts.
- MLIR-produced TFLite graphs reuse tensor names (`mul_12` appears many
  times); the translator builds unique ONNX names per tensor, keeping the
  signature names (`color_image`, `identity.coefficients`, `expression.coefficients`,
  `rotations.rotmats`, `translation.camera`, `input_expression`, `Identity`,
  `image`, `landmarks_pixel`, `landmarks_variances`).
- TFLite ops mapped: FULLY_CONNECTED (→ Gemm transB), CONV_2D / DEPTHWISE_CONV_2D
  (NHWC→NCHW with explicit SAME pads), MEAN, SUB, MUL, ADD, DIV, RSQRT, GELU
  (approximate tanh form), LOGISTIC, SOFTMAX, RESHAPE, TRANSPOSE,
  BATCH_MATMUL, CONCATENATION, SPLIT (TFLite input order is `(axis, input)`),
  PACK, SLICE, STRIDED_SLICE, GATHER_ND, CAST, SQUARE, MAXIMUM, MINIMUM,
  ABS, NEG, EXP, LOG, RELU, SIGN, LESS_EQUAL, SELECT.
- The two ViT models are saved with ONNX external data (`*.onnx.data` beside
  the `.onnx`); the mapper is a single small file.
- Both GMR signatures are converted; the camera-conditioned subgraph adds
  LESS / GREATER_EQUAL / SELECT ops and two inputs (`color_image`,
  `camera_to_image`). It was verified against the official LiteRT signature
  runner (`ai_edge_litert.compiled_model`): max abs diff 1.6e-5 on identity,
  6e-6 on expression, 8e-7 on rotations, 1e-7 on translation.

Parity against the TFLite runtime (`U:\GNM\tools\verify_onnx.py`, random
inputs, CPU):

| Model | Output | max abs diff |
|---|---|---|
| mapper | 68 weights | 8.9e-7 |
| GMR | identity / expression / rotmats / translation | 6.9e-5 / 5.6e-6 / 5.4e-6 / 1.8e-7 |
| GLR large | landmarks (px) / variances | 7.6e-4 / 1.5e-1 (rel 8e-6) |
| GLR small | landmarks (px) / variances | 1.1e-3 / 1.2e-1 (rel 6.5e-6) |

## 4. What was integrated in this tree

| File | Role |
|---|---|
| `src/gnm.h`, `src/gnm.cpp` | GNM Head forward in C++ (double math, mirrors `gnm_common.py`): bind pose, joints, pose correctives, FK, LBS; loads either `.npz` variant; vertex groups exposed |
| `tools/gnm_forward.cpp` | CLI: `--model <npz> --coeff <dot.npz> --out <dot.npz> [--obj]` (`identity`, `expression`, `rotations`, `translation`, frame-major) |
| `src/gnm_openxr.h/.cpp` | 68 OpenXR weights → ARKit-52 (`face_arkit::canonical()` order) and → 24 `face::Params`; port of `EyeLookConverter` (`fill_eye_look`) |
| `src/gnm_openxr_params.inc` | Generated 24 × 68 bridge matrix (from `U:\GNM\tools\map_analysis.py`) |
| `src/gnm_predict.h/.cpp` | ROI framing (`set_aspect_ratio` + `expand` + `roi_from_box`), cv2-`warpAffine`-equivalent bilinear ROI extraction (constant/replicate/reflect borders, 99.6 % pixel-exact to cv2, remainder ±1 rounding), rotation-matrix → axis-angle (scipy convention) |
| `src/gnm_postprocess.h/.cpp` | Reference post-processors, stateful per frame: SelectiveSmoothing (JAW_DROP / TONGUE_OUT), Tongue (9-frame median + jaw/lip rules), EyeWink (full closure between thresholds) |
| `tools/gnm_post_probe.cpp` | Probe for the post-processors (`check_gnm_post_cpp.py` compares to a transcription of the reference, max diff 5e-8) |
| `src/gnm_refine.h/.cpp` | Lightweight C++ counterpart of the single-image Fitter: Adam (warmup-cosine, 2000-step reference schedule shape, b1 0.95 / b2 0.99 as the presets) on expression + rotations + translation (+ identity when `optimize_identity`, + focal length when `optimize_focal`, parameterised as u = focal / focal0) against the 729 GLR image-space landmarks; analytic gradients for expression/translation/identity/rotations (parameter-major contiguous basis sweeps; rotations chain through the world rotations, joint translation columns, LBS pivots and pose correctives, dR/dθ by central differences on the 3×3 matrix), central difference for the focal; loss = 2.0 · Σ_l w_l |proj_l - target_l|² / (2 · valid landmarks) (the reference LandmarkReprojectionLoss uses normalise_weights=False: averaged over the two coordinates of each valid landmark, not divided by Σw; weights 0.5/σ² from GLR variances, out-of-frame zeroed, then normalized 25000/D²·(w/median)^0.25 as OutOfFrameWeightsProcessor does) + 0.05·mean(expression²) + 0.1·mean(head joint rotation²) + 1e-3·mean(identity²) |
| `tools/gnm_openxr_probe.cpp` | JSON probe for the converters |
| `tools/gnm_predict_probe.cpp` | Probe for ROI framing/crop and rotvec (used by `check_gnm_predict_cpp.py`) |
| `tools/gnm_face_export.cpp` | `gnm_result.npz` (`openxr (T,68)`, optional `rotations (T,4,3)`) → `face_params.npz` (schema `face_track` writes) + optional ARKit npz |
| `tools/face_track.cpp` `--backend gnm` | **The landed inference path** (below) |
| `src/server.cpp`, `web/*` | `face_backend: "gnm"` accepted by the options API and the UI selector |
| `tools/check_gnm_cpp.py` | Parity against the NumPy reference (max abs error ~1e-8) |
| `tools/check_gnm_openxr_cpp.py` | Name map, bridge, eye-look fill, export → `face_points_probe` / `face_bones_probe` consume the result |
| `tools/check_gnm_predict_cpp.py` | ROI/crop/rotvec parity against numpy/scipy |
| `tools/gnm_temporal_probe.cpp`, `tools/check_gnm_temporal_cpp.py` | Synthetic smooth-sequence regression for the chunked temporal fitting (`gnm::refine_temporal`): reprojection error falls sharply and expression acceleration / translation velocity drop; also covers multi-chunk + anatomical terms |
| `tools/gnm_refine_probe.cpp`, `tools/check_gnm_refine_cpp.py` | Synthetic refinement regression: ground-truth params -> projected landmarks -> perturbed start -> refine; 250 steps take the reprojection error from ~20 px (53 px with the focal variant) to < 1 px, covering the identity and focal paths |
| `src/gnm_sticky_lips.h/.cpp` + `gnm_sticky_lips_data.inc` | Sticky-lips anatomical term (reference `StickyLipsLoss`): 5 x 19 upper/lower lip grids, closest-point correspondences, angle-weighted vertex normals on the 476 incident triangles (290-vertex subset), point-to-plane distances with the cosine ramp; forward parity against the official JAX loss 1.7e-5 vs 1.7e-5 and 2.26486e-4 vs 2.264854e-4; wired into the refinement gradients (expression / translation / rotations / identity; normals and correspondences treated as constants, as the reference does for correspondences) |
| `tools/gnm_sticky_probe.cpp`, `tools/check_gnm_sticky_cpp.py` | Sticky-lips probe and parity check against the official reference values |
| `src/gnm_eyeball.h/.cpp` | Eyeball-eyelid contact (-0.2 mm offset, `eyelid_shrinkwrap`) and intersection (+1 mm offset, `eyelid_keepabove`) terms, weight 1e5 each: sclera diameter pair, corneal apex and limbus markers per eye, spherical + corneal-bulge surface, side-restricted check vertices from the fitter vertex groups (`vertex_groups/*.npz`); forward parity vs official JAX totals 1.140718e-3 vs 1.140698e-3 and 6.684470e-3 vs 6.683744e-3; gradients analytic for lid vertices, marker vertices by central differences |
| `tools/gnm_eyeball_probe.cpp`, `tools/check_gnm_eyeball_cpp.py` | Eyeball probe and parity check against the official reference values |
| `src/gnm_convex_hull.h/.cpp` | Teeth / tongue convex-hull intersection terms (reference `ConvexHullIntersectionLoss` as configured by `build_face_loss`): upper and lower teeth-and-gums hulls tested against 192 FPS-sampled mouth-region vertices (weight 1e8), tongue tip / middle / back hulls tested against 400 sampled vertices (weight 1e5), 2 mm padding; hull triangles, hull vertices, sampled query indices, weights and padding are precomputed with the official Python builder (`U:\GNM\tools\make_hull_data.py`) into `vertex_groups/convex_hull_tests.npz` (926-vertex subset). Signed distance = max over triangle planes of n·q - max_u(n·h_u); loss = weight * mean(min(sd - padding, 0)^2) summed over the five tests. Forward parity vs official JAX: seed-3 expression-2.5 pose 1.494602 vs 1.494546, zero-penetration pose 0 vs 0; gradients analytic for query, support and triangle vertices (relative error vs central differences 9.6e-8) |
| `tools/gnm_hull_probe.cpp`, `tools/check_gnm_hull_cpp.py` | Convex-hull probe (with `--check-grad`) and parity check against the official reference values |

### `face_track --backend gnm`

Per frame, after the existing MediaPipe detector found the face box:

1. Undo the detector's `face_margin` to recover the face box.
2. Optional **GLR refinement** (`--gnm-glr small|large|off`, default `large`,
   the reference preset's `vit_large`):
   the reference `IterativeDetector` loop — ROI 448×448 with expansion 0.2
   (constant border), run GLR, wrap the 729 landmarks in a tight box, repeat up
   to 3 passes or until IoU ≥ 0.95.
3. **GMR**: ROI 252×252, expansion 0.2, replicate border, RGB uint8 →
   `identity`, `expression`, `rotations.rotmats`, `translation.camera`.
   Rotmats → axis-angle (`gnm::rotation_matrices_to_rotvec`).
   When `gmr_head_camera.onnx` is present it is preferred over the image-only
   graph: `camera_to_image` is the fitter's default intrinsics (focal =
   max(image width, height), principal point at the image centre) mapped
   through `source_to_roi` (`gnm::image_intrinsics` / `gnm::crop_intrinsics`).
   The predicted pose is then consistent with that camera (reprojection
   against the GLR landmarks: median 3.6 px in the Python check, 5.8 px from
   the C++ stage; the image-only graph's implicit crop camera gives ~16 px and
   needs a PnP step to line up). The GMR identity is clamped to RMS ≤ 1.5
   (`GMRProcessor.max_identity_rms`), then the reference `GNMPnPInitializer`
   replaces the root pose: `gnm::refine_pose_pnp` solves the rigid pose of
   the neutral landmarks (root rotation zeroed, expression and the other joint
   rotations kept, translation zero) against the observed 2D landmarks with a
   trimmed Gauss-Newton (8 px inlier threshold, unweighted, valid landmarks
   inside the frame) and writes the root rotation and the parameter
   translation (`t_cam + R·root_bind − root_bind`). Measured on
   `ai-harness`: GMR median reprojection 4.2 px mean-of-frames → PnP
   converged inliers rms ≈ 2.3 px (frame 60: 6.5 → 2.4 px). Runs whenever
   GLR landmarks exist, also with `--gnm-fit 0`.
4. **Mapper**: expression → 68 OpenXR weights; `fill_eye_look` from the two eye
   joint rotations; the reference post-processors in README order
   (SelectiveSmoothing → Tongue → EyeWink); `gnm_openxr::to_params` →
   24 `face::Params`; gaze from the `eyes_look_*` channels; head pose from the
   `head` joint rotation (degrees).
5. **Refinement** (`--gnm-fit N`, default 0 = off; `--gnm-fit-identity` also
   refines identity, `--gnm-fit-focal` also refines the focal length — both
   kept across frames and frozen after the first 100 tracked frames, like the
   reference video preset's calibration stage): when `N > 0` and GLR
   landmarks are available, `gnm::refine_landmarks` runs N Adam steps on
   expression (383), rotations (12) and translation (3) (plus identity / focal
   with the flags) against the 729 GLR image-space landmarks, from the GMR
   estimate; the sticky-lips term (weight 1e-3, 1.5 mm gap) is always included
   and the eyeball contact/intersection terms (weight 1e5 each) are included
   when `<gnm-dir>/vertex_groups/` (the fitter vertex group npz files) is
   present, as are the teeth / tongue convex-hull intersection terms
   (`convex_hull_tests.npz` in the same directory, reference weights 1e8 /
   1e5): the sample clip has no hull penetration so its reprojection is
   unchanged (4.27 / 1.11 px), and a stress pose (expression 2.5) exercises
   the teeth and tongue hulls while the fit stays stable. The anatomical terms
   together cost about +60 % per step. It loads `gnm_head.npz` and the landmark indices from
   `glr_meta.json`; GLR `landmarks_variances` become the observation weights;
   the focal used is written to `face_gnm.npz: focal (T,)`. Sample portrait
   reprojection error (image-space, camera intrinsics of the fitter):

   | run | mean | median | p90 |
   |---|---|---|---|
   | GMR only (`--gnm-fit 0`, GLR small) | 9.91 px | 5.76 px | 24.5 px |
   | `--gnm-fit 300` (GLR small) | 4.27 px | 1.11 px | 13.9 px |
   | `--gnm-fit 2000` (GLR large) | 3.82 px | 0.65 px | 14.9 px |
   | `+ --gnm-fit-identity` (GLR large, 2000) | 2.14→1.84 px | 0.40→0.38 px | 7.2→5.3 px |
   | `--gnm-fit 300 --gnm-fit-focal` (GLR small) | 3.16→3.29 px | 0.93→1.06 px | 9.6 px |
   | official JAX Fitter, 300 steps (reference) | 1.44 px | 0.59 px | 4.3 px |

   End-to-end check through the server: a project with
   `flow_options: {face_backend: "gnm", face_gnm_fit: 300,
   face_gnm_fit_identity: true}` posted to `POST /api/jobs {"from":"face"}`
   finished (`state: finished`), wrote `face_params.npz` and `face_gnm.npz`,
   served the latter at `/api/projects/<id>/face_gnm.npz` (HTTP 200), and
   its reprojection error measured mean 2.96 px / median 0.76 px on the
   sample clip.

   The model manager (`GET /api/models`) lists the nine GNM assets
   (`gnm_gmr_graph`, `gnm_gmr_plain_graph`, `gnm_glr_small_graph`,
   `gnm_glr_large_graph`, `gnm_mapper_graph`, `gnm_shape_model`,
   `gnm_glr_meta`, `gnm_expression_gram`, `gnm_convex_hull_tests`), each
   `ready` on the deployed server, so verify/import/download in the UI covers
   them like the other model files.

   The server exposes the knobs as project options `face_gnm_fit` (0..20000),
   `face_gnm_fit_identity` and `face_gnm_fit_focal`, passed through to
   `face_track` when the backend is `gnm`. Cost after the analytic rotation
   gradient: ~0.6 s per frame at 300 steps (was ~1.2 s with finite differences;
   results identical), scaling linearly in the step count (CPU, single
   threaded). The focal run moved the focal from 480 to 615 → 666 px over
   three identical frames, the expected scale/depth trade-off controlled by
   the 100-frame freeze.

6. **Temporal fitting** (`--gnm-temporal N`, default 0 = off; `--gnm-temporal-chunk 65`,
   `--gnm-temporal-overlap 1`): after the per-frame pass, `gnm::refine_temporal`
   runs the reference video preset's chunked stage — chunks of 65 frames with
   stride 64 (last chunk clamped), chunks after the first freezing the frames
   before `start + overlap`, each chunk optimized `N` Adam steps (same
   warmup-cosine schedule) over every frame's expression, rotations and
   translation with identity and focal frozen. Loss = the per-frame
   single-image loss of step 5 for every frame plus the reference temporal terms
   (temporal.py): `pose_temporal` on the rotation matrices (order 1, weight 1.0;
   per-joint weights from joint names: eyes 0.1, jaw 1.0, other 10.0),
   `translation_temporal` (order 1, weight 1e4), vertex velocity (order 1) and
   acceleration (order 2) on the bind-pose expression vertices (weight 5e4
   each), evaluated through the precomputed expression Gram matrix
   `B^T B` (`gnm_expression_gram.npz`, 383 x 383, `components = V * 3`) so the
   vertex dimension never appears explicitly. Frame gradients run in parallel
   across hardware threads (one buffer set per thread). The refined frames are
   re-mapped through the OpenXR mapper and the post-processors and re-emit the
   24 parameter rows (source = 3). Options: `--gnm-temporal <steps>`,
   `--gnm-temporal-chunk <n>`, `--gnm-temporal-overlap <n>`; server project
   option `face_gnm_temporal` (0..20000) and sidebar field "GNM temporal steps".
   Validation: `gnm_temporal_probe` + `check_gnm_temporal_cpp.py` (synthetic
   smooth sequence, 8 frames: reprojection error and expression acceleration /
   translation velocity decrease; calibration, multi-chunk + anatomical and
   temporal-term parity cases pass; deterministic pose sampling). The four
   weighted temporal losses at the initial parameters were compared directly
   against the official `temporal.py` functions on the same sequence
   (`U:\GNM	ools	emporal_parity.py`): pose 2.349088667e-3 vs 2.349088682e-3
   (rel 6e-9), translation 2.206067741e-1 vs 2.206068406e-1 (rel 3e-7), vertex
   velocity 8.815436624e-3 vs 8.815436998e-3 (rel 4e-8), vertex acceleration
   2.294977941e-2 vs 2.294977726e-2 (rel 9e-8); the check script pins these
   official values. Server end-to-end with
   `flow_options: {face_backend: "gnm", face_gnm_fit: 300, face_gnm_temporal: 200}`
   finished in 15 s and served `face_gnm.npz` (HTTP 200), with the temporal
   pass adding ~5 s for 3 frames.
7. **Keyframe calibration** (`--gnm-calibration N`, default 0 = off): `gnm::refine_calibration`
   runs the reference calibration stage — up to 100 uniformly sampled valid
   frames (linspace, unique), jointly optimizing the shared identity plus every
   keyframe's expression, rotations and translation for `N` Adam steps with
   the temporal terms disabled, expression prior weight 1.0 (the stage
   override) and the other priors unchanged; focal stays fixed at the default
   (official `optimize_focal_length` default is False). Frame gradients run in
   parallel; after calibration the refined identity is written to every valid
   frame's `identity` row, the keyframes are re-emitted through the mapper /
   post-processors and the 24 parameter rows. Order in `face_track`:
   per-frame refinement → calibration (when enabled) → temporal (when enabled).
   Validation: `gnm_temporal_probe --calibration` (finite-difference gradient
   check rel 3e-4; synthetic 8 frames, 150 steps: reprojection 8.20 → 0.71 px)
   and server end-to-end `flow_options: {face_backend: "gnm", face_gnm_fit: 300,
   face_gnm_calibration: 100, face_gnm_temporal: 100}` finished in 14 s with
   finite, take-consistent identity. Server project option
   `face_gnm_calibration` (0..20000) and sidebar field "GNM calibration steps".
   Long-run check on the server: a 141-frame clip (3-frame sample looped) with
   `--gnm-fit 100 --gnm-calibration 100 --gnm-temporal 50` tracked 141/141
   frames in ~2 min; calibration sampled 100 keyframes across the 141 frames,
   temporal ran three chunks (last chunk clamped), and the outputs were finite
   with one shared identity across frames. A temporal-free run of the same
   sequence gave a smaller expression velocity / acceleration with the temporal
   stage enabled (0.1705 → 0.1631 / 0.3360 → 0.3211 mean abs). The official
   stage order without the C++ per-frame refinement was also checked end to
   end: `flow_options: {face_backend: "gnm", face_gnm_fit: 0,
   face_gnm_calibration: 200, face_gnm_temporal: 100}` (GMR initialisation →
   keyframe calibration → temporal chunk fitting) finished in 9 s, wrote
   `face_gnm.npz` (HTTP 200) with a finite, take-consistent identity.
6. The parameters override the MediaPipe ones for the frame (source = 3) and go
   through the same one-euro smoothing; the MediaPipe landmarks still feed the
   clip overlay and the head-basis array.

Performance: GLR and GMR run on the ONNX Runtime CUDA provider; the GNM
refinement itself is dense CPU math. Per-frame refinement now runs after the
frame loop, with the first 100 frames (only while identity/focal calibration
is active) sequential and every later frame refined by a pool of up to 16
worker threads; without the per-frame identity/focal flags all frames run in
parallel (141 frames, 50 steps: 28 s vs ~76 s sequential). Identity/focal
optimisation is also covered by the joint keyframe calibration stage, so the
sidebar help recommends leaving those two flags off when calibration is
enabled.

Outputs: `face_params.npz` (unchanged schema — every existing sink reads it),
`face_gnm.npz` (beside it; `identity (T,253)`, `expression (T,383)`,
`rotations (T,4,3)` axis-angle, `translation (T,3)`, `openxr (T,68)`,
`arkit (T,52)`, `landmarks (T,729,2)` when GLR is on, `valid (T)`) — the same
keys `gnm_face_export` takes, so a GNM run can be re-exported. A held frame
(the 24-channel track repeats the last tracked sample for a frame the detector
missed, `valid == 2` in `face_params.npz`) repeats the last tracked GNM row in
every array, with `valid == 2` in `face_gnm.npz` too; leaving those rows zero
made the 3-D head and ARKit track drop to neutral for that one frame.

Options: `--gnm-dir <dir>` (default `<root>/models/graphs/face/gnm`),
`--gnm-glr small|large|off` (default `large`), `--gnm-cpu` (force CPU
provider), `--gnm-out`.
GMR/GLR use the ORT CUDA provider when available (falls back to CPU with a
note); the mapper runs on the CPU.

Viewer: a project whose `face_gnm.npz` exists (`has_gnm` in the project JSON)
shows extra toggles in the web UI. In the 3D viewport footer, **GNM Head**
draws the GNM head mesh (skin colour) and **GNM Points** draws the 729 GLR
sample landmark vertices on that head; in the clip header, **GNM Points** draws
the same 729 2-D sample landmarks (the fitter's observations from
`face_gnm.npz: landmarks`) over the video. The mesh and vertices come from three
routes on the server: `GET /api/projects/<id>/gnm/mesh` (binary: header
`<4 x uint32: vertex_count, triangle_count, landmark_count, frames>`, then
`triangle_count * 3` and `landmark_count` uint32 indices), `GET
/api/projects/<id>/gnm/head?frame=N` (raw float32 vertices, `vertices * 3`,
computed on demand with the C++ GNM forward from that frame's
identity/expression, with head-pose rotations and translation cleared so the
mesh is in the canonical template frame) and `GET
/api/projects/<id>/gnm/landmarks2d` (raw float32 `frames * 729 * 2`). The head
mesh and the landmark index list are cached once per server process
(17 821 vertices, 35 324 triangles).

The 3-D head and the face overlay are aligned with the skeleton's body axes
(up from hips to head, forward from the shoulder line), never with the head
joint's own rotation: a head bone that turns with a camera cut cannot rotate
the overlays. The GNM head is auto-sized from the template head box
(`x 0.183, y 0.247, z 0.215 m`, centre `(0, 0.2836, 0.0388)`) against the
avatar's estimated head height (`0.145 × bodyHeight`) and placed one head
width to the right of the head bone by default; the sidebar exposes **GNM head
offset (heads)** (default 1) and **GNM head scale** (default 1 = auto), stored
with the project workspace (`workspace.gnmHead`).

Validation on the 4090 server (GNM's sample portrait, `test_project`):

- ONNX vs TFLite and C++ vs the Python pipeline on the same decoded frame and
  crop: identity 1e-3, expression 8e-4, rotations 1e-4, translation 5e-6;
  `openxr` matches once `fill_eye_look` is applied on the Python side.
- Official GNM package (py3.12 venv, TFLite via `ai-edge-litert`) on the same
  frame: ROI source differs by 0.13 px (float32 vs double rectangle maths);
  outputs agree to identity mean 2.6e-3 / expression mean 2.5e-3.
- Timing (12-frame clip, 4090): 3.0 s with `gnm-glr off`, 4.0 s with
  `small`, 6.0 s with `large` — all including the one-time session load.

### Reference parity audit (2026-12-26)

Compared against the reference video pipeline (`gnm/prediction/examples/
fit_gnm_to_video.py`, `fitter/scenarios/presets.py::video_preset`): GLR →
GMR → `GNMPnPInitializer` → calibration (2000 steps, up to 100 uniform
keyframes, expression prior 1.0) → `temporal_fitting` (2000 steps per chunk,
chunk 65 / overlap 1 / freeze_overlap, identity and focal frozen), with
`optax.adam(b1=0.95, b2=0.99)` and the loss from `face_losses.build_face_loss`
(landmark 2.0, identity 1e-3 with teeth ×100, expression 5e-2, head-pose
1e-1, pose temporal 1.0, translation temporal 1e4, vertex velocity /
acceleration 5e4, sticky lips 1e-3, eyeball contact/intersection 1e5, teeth
hull 1e8, tongue hull 1e5 — weights already matched). Fixed on this date:

- **Adam moments**: `kAdamBeta1/2` 0.9/0.999 → 0.95/0.99 (the preset's
  optax defaults); applies to all three stages.
- **Temporal stage relative weight**: the reference loss is a *mean over the
  chunk's frames* for the per-frame terms plus the temporal terms (means over
  time). Our per-frame gradients are summed, so the temporal gradients now
  carry a factor *m* (chunk frames). Previously the temporal terms were m×
  (≈ 65×) weaker than in the reference — the main reason residual jitter
  survived the temporal stage.
- **Calibration identity prior**: same argument — the identity prior (and its
  100× teeth weighting) is not per-frame in the reference, so with K keyframes
  its gradient takes the factor K (previously effectively K× weaker).
- **Landmark observation weights**: after the 0.5/σ² precision weights (σ =
  sqrt(variance) scaled from ROI to image pixels, floor 1e-3) and zeroing
  out-of-frame landmarks (`OutOfFrameWeightsProcessor` ZERO), the weights are
  normalized the way the processor's default `normalize=True` does:
  `25000 / D² · (w / median(w))^0.25` over valid landmarks, `D` the diagonal
  of their 2D bounding box (all zero for a degenerate frame).
- **Identity clamp**: GMR identity RMS capped at 1.5 (`max_identity_rms`).
- **Pose initialization**: `GNMPnPInitializer` ported (`gnm::refine_pose_pnp`,
  see step 3 above).
- `check_gnm_temporal_cpp.py` multi-chunk case raised from 60 to 200 steps
  (60 steps no longer converges under the reference weighting).
- Validation run: `_parity_ai_harness` (copy of ai-harness) with the reference
  preset values (fit 0 / calibration 2000 / temporal 2000) finished in ~26 min
  (vs ~12 min for 300/1000/500): reprojection median 1.31 px mean-of-frames,
  GNM head vertex acceleration 0.068 mm, identity RMS 1.05 — against 1.24 px /
  0.077 mm / 2.26 for the older 300/1000/500 output produced before these
  fixes (temporary copy removed afterwards).

Known remaining differences (by design or not yet matched):

- Box source: ours uses the MediaPipe face detector's box each frame (undoing
  `face_margin`) as the initial ROI; the reference tracks the ROI with
  `LandmarkTracker` (`SlidingWindowDetector` on the first frame, then the
  previous frame's landmark ROI with normalized-sigma spike filtering and
  re-acquisition). Judged not needed for the result: the iterative GLR ROI
  loop re-derives the ROI from the landmarks until IoU ≥ 0.95, so a converged
  frame lands on the same landmark box whatever the initial box was, and the
  per-frame detector keeps re-acquisition on every frame.
- GLR ROI refinement: ours runs up to 3 passes stopping at IoU ≥ 0.95
  (`IterativeDetector` defaults, used by the reference tracker); the video
  example's `DenseLandmarksProcessor(refinement_steps=1)` runs the first pass
  plus one refinement. Ours never refines less than the example does.
- Default GLR model: now `--gnm-glr large` (the example's `vit_large`), with
  `--gnm-glr small` (`edge_xxs`, 33 MB) kept as the fast option. Measured on
  `ai-harness` (GMR+PnP only): small vs large landmarks differ by 1.7 px median
  (p95 10.8 px), landmark acceleration 2.58 → 2.22 px, GMR pose rotation step
  0.137 → 0.083.
- Stage schedule: the server's defaults and the sidebar defaults now follow the
  reference video preset — `--gnm-fit` 0, calibration 2000 steps, temporal 2000
  steps per chunk (the sidebar's two step fields default to 2000; a project
  that stored its own values keeps them, e.g. ai-harness still has 300/1000/500).
- Calibration keyframes: sampled uniformly among GLR-valid frames (reference:
  linspace over all frames, truncated to int) — kept: an invalid frame cannot
  serve as a keyframe either way.
- The reference fitter also optimizes a shared global camera position (no
  prior); we keep the camera at the origin and optimize per-frame translation
  — the temporal prior is difference-only, so the common offset is
  unconstrained both ways (no effect).
- Output-side additions that are not in the reference: bilateral 9-tap
  temporal stabilisation, conjugate gaze (shared pitch/yaw, 5-frame median +
  3-tap), eyeBlink rebuilt from the post-trim closure with a local baseline and
  dead zone — the reference emits the fitter's parameters as they are.

## 5. ARKit compatibility

The 68 OpenXR channels are the OpenXR/Android subset that is largely
ARKit-derived; `gnm_openxr::to_arkit` maps them to all 52 ARKit names in one
table:

- **Direct 1:1** (most): `eyes_closed_l → eyeBlink_L`,
  `jaw_drop → jawOpen`, `jaw_thrust → jawForward`,
  `jaw_sideways_{left,right} → jawLeft/Right`, `lid_tightener → eyeSquint`,
  `upper_lid_raiser → eyeWide`, `cheek_raiser → cheekSquint`,
  `lip_corner_puller → mouthSmile`, `lip_corner_depressor → mouthFrown`,
  `lip_stretcher → mouthStretch`, `upper_lip_raiser → mouthUpperUp`,
  `lower_lip_depressor → mouthLowerDown`, `dimpler → mouthDimple`,
  `lip_pressor → mouthPress`, `nose_wrinkler → noseSneer`,
  `lips_toward → mouthClose`, `chin_raiser_t/b → mouthShrugUpper/Lower`,
  `outer_brow_raiser → browOuterUp`, `brow_lowerer → browDown`,
  `tongue_out → tongueOut`.
- **Eye-look side names differ**: OpenXR names the direction of gaze in the
  subject's frame; ARKit names in/out. `eyes_look_right_l` is the left eye
  looking toward the nose = `eyeLookIn_L`; `eyes_look_left_l = eyeLookOut_L`
  (mirror for the right eye).
- **Merged**: `browInnerUp` = mean(`inner_brow_raiser_l/r`), `cheekPuff` =
  mean(`cheek_puff_l/r`), `mouthPucker` = mean(`lip_pucker_l/r`),
  `mouthFunnel` = mean of the four `lip_funneler_*` corners,
  `mouthRollUpper/Lower` = mean of the upper/lower `lip_suck_*` corners.
- **Dropped (OpenXR-only, 8 channels)**: `cheek_suck_l/r`,
  `lip_tightener_l/r`, `tongue_left/right/up/down`.
- **Not expression channels**: `eyes_look_*` (filled from eye joints) and the
  `neck`/`head` joint rotations.

The existing `face_arkit` module drives only 28 of 52 channels from
MediaPipe-derived `face::Params`; the GNM path covers all 52 directly
(`face_gnm.npz: arkit`, or `gnm_face_export`).

### GNM → ARKit track in the pipeline

- `face_arkit_export --gnm <face_gnm.npz>` takes the 52 weights straight from
  the `arkit` array (already mapped through the OpenXR table above, clamped to
  0..1) instead of the 24 → 52 table; `--glb` / `--names` narrowing, coverage
  and `--mmd-morphs` aliases work as before. Verified on a project's
  `face_gnm.npz`: 52 weights, max difference vs `face_gnm.arkit` 5e-11.
- After a GNM face stage the job runner (`run_chain`) automatically runs
  `face_arkit_export --gnm ... --out face_arkit.json`, so a project with a GNM
  face solve carries its standard ARKit-52 track without an extra click.
- Every consumer of the ARKit track prefers the GNM track while it is the
  current solve (`face_gnm.npz` at least as new as `face_params.npz`; a later
  MediaPipe/SMIRK run supersedes it): the `/face/arkit` route, the face-blend
  route, the ARKit → FLAME map route and `blend_bundle` (which narrows to the
  staged VRM/GLB head's own blendshapes or the MMD morph names). A model with
  ARKit-52 shape keys (e.g. VRoid, whose 125 shape keys include all 52 ARKit
  names) is therefore driven automatically after a GNM face run.

### Head pose from the face fit

The body tracker's head joint reads a level-gaze head pitched down: on
`1nk41157no` its head elevation is -16.7° mean (range -20.7..-7.9) against the
GNM face fit's -9.2° (range -16.3..+5.3), and on the two-camera
`ai-harness-crash-course-2c_cefsqeaq` -19.6° against -4.0° — the same
"level gaze becomes looking down" on every character.

- `retarget_rig --face-head <face_gnm.npz> --camera <flow_camera.npz>` takes the
  face fit's head elevation (`R_neck · R_head` applied to the template's +z
  forward, converted to world through `camera_RT_yup`, 5-frame smoothed, gaps
  held) and replaces the source head's pitch while keeping its yaw and roll;
  the correction is clamped to ±45°. Only the pitch is taken — the camera yaw
  cut of a multi-camera clip cannot move a pitch (the face fit's camera-frame
  yaw jumps ~40° at the cut while its pitch stays smooth).
- The character take route and `blend_bundle` pass both files when they exist;
  the take receipt records `face` as an input, so a later face re-run makes the
  take stale and it is rebuilt with the new pose on the next selection.
- Measured after the rebuild: 1nk VRoid/Kazusa head elevation -9.3° mean
  (range -16.2..+4.6), ai-harness -4.4° (range -14.0..+8.6), matching the face
  fit; the body mesh (`motion.bvh`) is unchanged.

### Shape-key expressions on a character in the viewer

- `rig_import.py` exports every mesh's shape keys as
  `mesh_<i>_shape_deltas` (f32 `[keys, vertices, 3]`, world metres, split-vertex
  order, row 0 = Basis zeros) beside `positions`; the VRoid Face mesh carries
  125 keys (52 ARKit/VRM 1.0 names + VRoid's own `Fcl_*`).
- The web viewer reads the deltas from `rig.bin`, matches key names to the
  `face_arkit.json` columns with the engine's `face_arkit::key` normalisation
  (`browDownLeft` ≡ `browDown_L`), and adds each weight's displacement to the
  baked face vertices, carried by the head bone's world rotation and the take's
  yaw (`R · C · Z(turn)`, the skinned path's own matrix). Verified in Edge on
  `1nk41157no` frame 5 (jawOpen 0.67): the VRoid's mouth opens.
- The descriptor grew ~7 MB for the VRoid; an older `rig.bin` without the
  buffer simply draws the neutral face.
- Eye blink scale: the OpenXR `eyes_closed_*` from the GNM mapper reads ~0.5 at
  a full blink (the official EyeLookConverter cuts it further by 0.5 × look-down,
  so a blink with a downward gaze stores ~0.2-0.4) and is not zero with the
  gaze merely down. ARKit's `eyeBlink_L/R` closes the lid at 1.0, so `face_track`
  builds it from the **post-trim** closure minus its local slow level
  (30th percentile of ±4 frames within a segment, so a downward gaze does not
  read as a partial blink) with a small dead zone:
  `eyeBlink = clamp((closed - baseline - 0.06) / 0.10, 0, 1)`.
  Measured: `1nk41157no` blink frames read 1.0 instead of 0.30; `ai-harness`
  blink frames (124-127, 226-228) read 0.6-1.0 while the look-down section (frames
  176-199) stays 0 instead of flickering at 0.15-0.30, and the ARKit track's
  mean |Δ²| drops from 0.030 to 0.011.
- Temporal stabilisation: each frame is solved against its own landmarks, so a
  small face (wide shot) leaves a frame-to-frame wobble in the 383 expression
  coefficients that the exported head (PC2) and the ARKit track show as
  shimmer. After the refinement stages `face_track` runs an offline symmetric
  edge-preserving (bilateral) 9-tap window over expression, rotations and
  translation per tracked segment: the spatial kernel is
  `[1,8,28,56,70,56,28,8,1]`, the range weight `exp(-d² / 2σ²)` with σ = 3.5 ×
  the take's median one-frame expression step, `d` the distance between the
  neighbour's and the frame's 383 coefficient vectors (read from the unsmoothed
  buffers, one shot, so the filter stays symmetric). Neighbours holding the same
  expression average out; a blink or a jaw drop is far from them in `d` and
  keeps its height (a fixed 13-tap window or a plain binomial flattened the
  3-frame blinks in the ARKit blink weight). A step above 8× the median step
  (camera cut) breaks the segment so a genuine jump is not smeared. OpenXR,
  ARKit and the 24-channel track are then re-emitted from the smoothed series
  through the same post-processors. On `ai-harness` the GNM head vertex
  acceleration drops from 0.41 mm (raw) to 0.077 mm mean (frame-to-frame
  displacement 0.31 → 0.15 mm, p95 of the per-frame worst vertex 5.7 → 1.5
  mm); the cut at frame 200 keeps its step; the strongest real expressions keep
  ~72 % of their excursion and the ARKit blink weight still saturates at 1.0
  (blinks 124-127, 226-228; the look-down stretch stays 0).
- Conjugate gaze: the two eye joints are solved independently against a small
  face (they disagree 2.1° pitch / 5.9° yaw RMS on `ai-harness`), so the gaze
  controls flickered at ~0.9°/frame. After the smoothing pass both eye joints
  receive one shared pitch/yaw (the mean of the two, roll dropped),
  median-filtered over 5 frames (a fixation holds, a saccade is a step the
  median keeps) and 3-tap smoothed (`[1,2,1]/4`). Measured gaze-target jitter
  (cut frames excluded) 4.7 → 1.36 mm RMS (0.86° → 0.25°/frame), the same in
  the exported Rigify rig's `eye.L` control; the smoothed gaze keeps 92–99 %
  of its yaw/pitch std.

## 6. Is there a bone-based expression system to map?

GNM ships **no facial bone rig** (4 joints, expression is blendshapes), but
the project's own 20-bone layer (`face_bones`, plus `face_points` and
`face_rig`) is linear in the 24 `face::Params` channels, and a bridge exists:

- `U:\GNM\tools\map_analysis.py` measures the `gnm_openxr_head` mesh the same
  way `face_params.cpp` measures MediaPipe landmarks (68 sparse landmarks +
  cheek region centroids; rest-referenced ratios of interocular distance),
  takes each OpenXR channel's unit response, and writes the 24 × 68 matrix
  `face::Params ≈ A · w` to `U:\GNM\out\openxr68_to_params.json`
  (`src/gnm_openxr_params.inc` is its C++ copy).
- Feeding `A` through `face_bones::pose` gives the 20-bone rig GNM motion with
  GNM's geometry. 63 of 68 channels reach the 24 channels; the 5 tongue
  channels do not (the rig's tongue bone is reserved), and
  `cheek_suck_l/r`, `lip_tightener_l/r` only move params weakly.
- Limits: `face_bones` clamps saturate some mixed weights (rows
  `jaw_forward`, `squint_*`, `mouth_wide`, `lip_pucker`, `lip_roll_*`,
  `cheek_up_*` reach |A| up to 2.5); `inner_brow_raiser` (a lift) is used as
  the proxy for `brow_inner` (an inward travel). For full expressiveness the
  ARKit-52 path is the better sink.

## 7. Remaining work

- The reference JAX Fitter is replaced by the C++ `gnm_refine` (above): the
  camera-conditioned GMR pose + default intrinsics reproduce the fitter's
  camera convention; expression/pose/translation/identity optimisation, the
  single-image loss (including the 100× teeth identity-prior weight), the
  anatomical terms (sticky lips, eyeball contact/intersection, teeth / tongue
  convex-hull intersection) and the video preset's chunked temporal stage
  (`gnm::refine_temporal`: pose / translation / vertex velocity + acceleration
  temporal terms, ChunkSampler layout with freeze_overlap) and the 100-keyframe
  joint calibration stage (`gnm::refine_calibration`) are ported. Not
  ported: the JAX optimiser's exact tuning (our calibration/temporal stages run
  after the C++ per-frame refinement rather than directly from the GMR
  initialisation). The official fitter was also run on the 4090
  (py3.12 venv with JAX) for reference: it keeps camera rotation 0 and
  position 0, focal = max image dimension, principal point at the image centre.
- `convex_hull_tests.npz` and `gnm_expression_gram.npz` in
  `models/graphs/face/gnm` are precomputed artifacts (hull triangles + FPS
  query samples; expression Gram matrix B^T B for the temporal vertex terms);
  regenerate them with `U:\GNM\tools\make_hull_data.py` and
  `U:\GNM\tools\make_expr_gram.py` if the shape model or vertex groups change.
- The GNM probes sample poses with a deterministic Box-Muller normal built on raw `std::mt19937` outputs (not `std::normal_distribution`), so the official reference values hold on both MSVC and libstdc++; all nine `check_gnm_*_cpp.py` checks pass on the Linux server (with `GNM_WEIGHTS`) as well as on Windows.
- The post-processors are ported and run in `face_track` (see section 4);
  the stage's one-euro smoothing still applies afterwards to the mapped 24
  channels.
- `face_gnm.npz` is written and served by the project file route
  (`/api/projects/<id>/face_gnm.npz`); sinks read `face_params.npz` unchanged.
