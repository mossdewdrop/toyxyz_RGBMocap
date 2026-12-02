# Model conversion

The application ships no PyTorch. Every network is converted once, offline, into
ONNX graphs (plus a few data files and TensorRT engine caches) that the C++
services load. This document is the guide to that conversion: what to produce,
how to produce it, how to check it, and what must not be changed.

**No model files are provided here** — not the converted graphs and not the
source checkpoints. Obtain each network from its own provider, under that
provider's terms (the table in [What the engine loads](#what-the-engine-loads)
and the rights summary in the repository README list which ones), then run the
conversion yourself. A build without a converted store starts, serves the page
and reports the missing graph instead of running a chain.

- [What the engine loads](#what-the-engine-loads)
- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
- [Stage reference](#stage-reference)
- [Native graph rewrites](#native-graph-rewrites)
- [TensorRT engine caches](#tensorrt-engine-caches)
- [Verifying the install](#verifying-the-install)
- [Numerics](#numerics)
- [Common tasks](#common-tasks)
- [Troubleshooting](#troubleshooting)

## What the engine loads

| Path under `models/` | Produced by | Consumed by | Note |
|---|---|---|---|
| `graphs/yolov8x.onnx` | `export_yolo.py` | `detector_service` | static batch 1, 640×640 |
| `graphs/osnet_x0_25.onnx` | `export_osnet.py` | `reid_service` | dynamic batch, 256×128 |
| `graphs/hamer/hand_pose.onnx` | `hamer_export.py` | `hamer_service` | 15 joint rotations only |
| `graphs/flow/vggt_pose_enc_mha.onnx` | `flow_export_vggt.py` + `flow_export_vggt_mha.py` | `vggt_service` | camera pose encoding |
| `graphs/flow/denoise_step.onnx` | `flow_export_dit.py` | `flow_dit_service` | one Euler step; the driver loops |
| `data/flow/decode_stats.npz` | `flow_export_stats.py` | `flowhmr_project` | decode mean/std + body template |
| `graphs/sam/backbone.onnx` | `sam_export_spike.py` + fp16 | `sam_service` | ViT-H, batch 1 |
| `graphs/sam/hand_backbone.onnx` | derived from the above | `sam_service` | same graph, batch 2 |
| `graphs/sam/token_init.onnx` | `sam_export_body_pieces.py` | `sam_service` | image features → 145 tokens |
| `graphs/sam/head_front.onnx` | `sam_export_body_pieces.py` | `sam_service` | token → identity/params/expr |
| `graphs/sam/mhr_plain.onnx` | `sam_export_mhr.py` | merged into the loop | body model, 664 MB weights |
| `graphs/sam/camera_project.onnx` | `sam_export_body_pieces.py` | merged | camera + 2D projection |
| `graphs/sam/keypoint_update.onnx` | `sam_export_body_pieces.py` | merged | folds keypoints back into tokens |
| `graphs/sam/hand_box_head.onnx` | `sam_export_body_pieces.py` | `sam_service` | decoder tokens → two hand boxes |
| `graphs/sam/body_loop.onnx` | `merge_sam_graphs.py` | `sam_service` | 6 decoder iterations unrolled |
| `graphs/sam/hand_loop.onnx` | `merge_sam_graphs.py --hand` | `sam_service` | same, two hands |
| `graphs/sam/decoder_layer*.onnx`, `decoder_norm.onnx` | `sam_export_layers.py` | input to the merge, development probes | folded into the loop |
| `graphs/sam/hand_*.onnx` (decoder stack) | `sam_export_hand_dynamic.py` | folded into the loop | dynamic batch |
| `data/sam/constants.bin` | `sam_export_constants.py` | `sam_service` | initial poses, positional embeddings, hand token blocks |
| `body_models/smplh/neutral/model.npz` | downloaded separately | export chain | SMPL-X body model |
| `yolo/yolov8x.pt`, `reid/osnet_x0_25_msmt17.pth` | downloaded separately | export chain | source weights |

The engine also builds TensorRT engines at run time from the graphs above; see
[TensorRT engine caches](#tensorrt-engine-caches).

Two rows hold extracted parameters rather than graphs: `data/sam/constants.bin`
(the driver's initial poses, positional embeddings and hand token blocks) and
`data/flow/decode_stats.npz` (the decode statistics plus the body model's joint
template and shape directions). Both come out of the same licensed weights, so
neither is committed — `data/` is ignored and a clone has nothing in it until the
`sam-constants` and `stats` stages produce the files and `convert.py install`
copies them in.

## Prerequisites

**The reference tree.** The exporters import the reference model code, and each
one resolves it with `ROOT = Path(__file__).resolve().parents[2]`, so they only
work from `<reference>/native_engine/export/`. `convert.py` enforces that by
copying the snapshot in before running anything: both the export scripts
(`native_engine/export/torch/`) and the module wrappers those scripts import
(`native_engine/proto/`) are versioned in this repository and copied into the
reference tree, which is also why neither has to be present there beforehand.

```
<reference>/                     e.g. torchref/
  mocap/                         the Python reference implementation
  models/                        the source weights (.pt, .pth)
  third_party/                   FlowHMR, sam-3d-body, OSNet, ...
  projects/_native_features_test/ fixture clip + tracking.npz — you supply both
  native_engine/proto/           exportable module wrappers — copied from this
                                 repository by convert.py
  native_engine/export/          where the export scripts run — likewise
  .venv/                         torch 2.14.1+cu130, onnx, onnxruntime
```

`convert.py` creates `native_engine/export/` and `native_engine/proto/` when they
are absent. It refuses a `--tree` that has no `mocap/` and no `PYTHONPATH` entry
providing one, because the exporters do `from mocap...`; this repository is the
usual mistake there, since it keeps `mocap/` under `_legacy_python/`.

The fixture is the one input the repository does not ship and cannot generate on
its own: `sam_export_spike.py` reads `gvhmr/input.mp4` and `gvhmr/tracking.npz`
from it to run the backbone on a real frame. Any clip containing a person works;
the tracking file comes from the detector the `yolo` stage exports —
`native_engine/tools/native_track.py --video <clip> --tracking <path>` writes it
(pass `--exe` when the built `detector_service` is not where its default looks,
see [docs/build.md](build.md)). Put the clip in as `gvhmr/input.mp4` beside it.
Only the `sam-backbone` stage and the SAM checks read it.

The wrappers are five modules, each a torch re-statement of a piece the C++ port
had to reproduce:

| Module | Imported by | Holds |
|---|---|---|
| `mhr_torch.py` | `sam_export_mhr.py` | the MHR body model, quaternion helpers |
| `mhr_head_torch.py` | `sam_export_body_pieces.py`, `sam_export_hand_front_pair.py` | the body head's front half |
| `sam_head_post.py` | `sam_export_body_pieces.py`, `sam_export_hand_dynamic.py` | `HeadTail`, `CameraProject` |
| `sam_kp_update.py` | `sam_export_body_pieces.py`, `sam_export_hand_dynamic.py` | `KeypointTokenUpdate` |
| `sam_token_init.py` | `sam_export_body_pieces.py`, `sam_export_hand_dynamic.py`, `sam_export_hand_token_init.py` | `TokenInit` |

`mhr_numpy.py` (a numpy port used to check `mhr_torch` without torch) and
`mhr_dump.py` (dumps the body model's tensors) sit beside them and are not
imported by the conversion itself.

**The interpreter.** Use the reference tree's `.venv`; `convert.py` finds
`<tree>/.venv/bin/python*`, `.venv/Scripts/python.exe`, or the same one level up
(the layout where the venv sits beside the reference tree) automatically. It is
not a stock interpreter: it needs `torch`, `onnx`, `onnxruntime` (CPU is enough),
`onnxconverter-common`, `ultralytics` for YOLO and `opencv-python` for the SAM
fixture. `--python PATH` overrides the search, and `PYTHONPATH` is inherited, so
an overlay-based runtime works too.

On the Windows development tree the pinned runtimes (`runtime\` plus the
`runtime_*` overlays) carry torch but **not** `onnx` or `onnxconverter-common`,
so the exports are currently run on the Linux box with the project `.venv`:

```sh
cd <reference>
.venv/bin/python native_engine/export/convert.py torch --tree .
```

To convert on Windows, add those two packages to a copy of the torch overlay
first; do not install them into the shared runtime.

**`RGB_MOCAP_SKIP_RUNTIME_CHECK=1`.** `mocap.runtime_registry` validates a pinned
interpreter path and patch version for each profile. The exports deliberately run
in the project venv instead, and that variable is the documented way to skip the
check. `convert.py` sets it for every stage; if you run a script by hand, export
it yourself.

**A GPU for one stage only.** `sam_export_spike.py` (the ViT backbone) asks for
CUDA; everything else runs on CPU. `hamer_export.py` activates the `exmr`
profile and uses that profile's own pinned runtime.

**Disk.** A full run writes roughly 15 GB into the reference tree's
`native_engine/onnx/`, most of it the 1.6 GB backbone (twice: fp32 and fp16) and
the 664 MB body model. Do not run it on a full filesystem — the failure mode is a
truncated `.onnx` that loads but produces wrong numbers.

## Quick start

```sh
# everything, in order, then install and verify
python3 native_engine/export/convert.py all --tree ../torchref

# the same in four explicit steps
python3 native_engine/export/convert.py torch    --tree ../torchref
python3 native_engine/export/convert.py install  --tree ../torchref
python3 native_engine/export/convert.py optimize
python3 native_engine/export/convert.py verify
```

`--tree` is not needed when the reference tree sits at `../torchref` or
`./torchref`, or when `RGB_MOCAP_TORCHREF` names it.

Useful flags:

| Flag | Effect |
|---|---|
| `list` | print every stage, its script and what it writes |
| `--only a,b` | run a subset of stages |
| `--skip a,b` | skip stages |
| `--force` | re-run stages that already finished |
| `--dry-run` | print the commands without running them |
| `--models DIR` | install somewhere other than `<tree>/models` |
| `--python PATH` | interpreter to use inside the reference tree |

Progress is tracked with a stamp per stage under
`<reference>/native_engine/onnx/.stages/`, because several stages deliberately
overwrite a file an earlier one wrote. `--force` ignores the stamps.

The reference tree's `onnx/` directory is left in place after a run: it is the
input to `install` and the place to look when a graph is suspect.

## Stage reference

Order matters. The list below is the order `convert.py` uses.

| # | Stage | Script | Writes | Cost / notes |
|---|---|---|---|---|
| 1 | `yolo` | `export_yolo.py` | `onnx/yolov8x.onnx` | minutes; also checks ORT parity on CPU |
| 2 | `osnet` | `export_osnet.py` | `onnx/osnet_x0_25.onnx` | minutes; dynamic batch, checked at 1/4/7 |
| 3 | `hamer` | `hamer_export.py` | `onnx/hamer/hand_pose.onnx` | needs the `exmr` profile |
| 4 | `vggt` | `flow_export_vggt.py --frames 4` | `onnx/flow/vggt_pose_enc.onnx` | longest single file (~4 GB with data) |
| 5 | `vggt-mha` | `flow_export_vggt_mha.py` | `onnx/flow/vggt_pose_enc_mha.onnx` | rewrites inter-frame attention to fused MHA; without it, a 77-view clip asks for 111 GiB |
| 6 | `dit` | `flow_export_dit.py` | `onnx/flow/denoise_step.onnx` | one step; the driver integrates 20 |
| 7 | `stats` | `flow_export_stats.py` | `data/flow/decode_stats.npz` | torch-free decoding |
| 8 | `sam-backbone` | `sam_export_spike.py` | `onnx/sam/backbone.onnx` | **needs CUDA**; fp32 |
| 9 | `sam-mhr` | `sam_export_mhr.py` | `onnx/sam/mhr_plain.onnx` (renamed) | level-order FK instead of per-joint: ~8× fewer nodes |
| 10 | `sam-layers` | `sam_export_layers.py` | `onnx/sam/decoder_layer{0..5}.onnx`, `decoder_norm.onnx` | CPU |
| 11 | `sam-body-pieces` | `sam_export_body_pieces.py` | `head_front`, `head_tail`, `camera_project`, `keypoint_update`, `token_init`, `hand_box_head` | restores the exporter the reference tree lost |
| 12 | `sam-hand` | `sam_export_hand_dynamic.py` | `onnx/sam/hand_decoder_layer*`, `hand_decoder_norm`, `hand_head_tail`, `hand_camera_project`, `hand_keypoint_update` | dynamic batch |
| 13 | `sam-hand-front` | `sam_export_hand_front_pair.py --batch 2` | `onnx/sam/hand_head_front.onnx` | both hands in one pass |
| 14 | `sam-hand-token` | `sam_export_hand_token_init.py` | `onnx/sam/hand_token_init.onnx` | prompt is a constant, not an input |
| 15 | `sam-fp16` | `sam_export_fp16.py --apply` | overwrites backbone + 12 decoder layers | io stays fp32; `Range` is cast-wrapped because fp16 has no kernel |
| 16 | `sam-hand-backbone` | derived | `onnx/sam/hand_backbone.onnx` | fp16 backbone with the batch pinned to 2 |
| 17 | `sam-merge` | `merge_sam_graphs.py` ×2 | `onnx/sam/body_loop.onnx`, `hand_loop.onnx` | 41 `Run` calls per frame become 1 |
| 18 | `sam-constants` | `sam_export_constants.py` | `data/sam/constants.bin` | |
| 19 | `sam-manifest` | `sam_manifest.py` | `onnx/sam/manifest.json` | I/O contract of the unmerged graphs |

Stage 16 is not an export: the ViT is batch-agnostic, so the two-hand backbone
is the one-hand graph with the batch dimension fixed. That derivation reproduces
the shipped file byte for byte.

Stage 17 needs the graph names `merge_sam_graphs.py` expects, which is why the
individual layers must exist even though the engine only loads the merged loops.

## Native graph rewrites

`convert.py optimize` applies four rewrites to the **installed** graphs. They are
idempotent and each is skipped when the graph is already in the target state.

### 1. `rewrite_trig.py` — remove Atan/Asin

ONNX Runtime's CUDA EP has no `Atan` or `Asin` kernel, so each one runs on the
CPU, dragging a device→host→device round trip and draining the stream. The
decoder loop inlines the head six times, which makes this the single largest
item in the SAM stage.

The rewrite replaces them with arithmetic the CUDA EP does implement: `|x|>1`
folds to `π/2 − atan(1/|x|)`, two halvings via `atan(u) = 2·atan(u/(1+√(1+u²)))`
bring the argument below 0.2, then an 11th-order Taylor in Horner form.
Accuracy: **2.4e-7** absolute, ≈2 ulp.

Applied to `body_loop`, `hand_loop`, `head_front`, `hand_head_front`.

It also makes the graphs eligible for CUDA graph capture, which is where most of
the gain comes from — a graph with a CPU node cannot be captured at all.

### 2. `resolve_if.py` — remove control flow

The exported backbone carries `If` nodes whose condition is `Size(Shape(x))`
arithmetic — a rank test that never depends on data. Inlining the taken branch
removes the host round trip and is required for capture. `--assume then|else`
forces a branch when the condition is constant but not derivable from shapes;
HaMeR's `shape[1] == 1` is that case, and the shipped graph is bit-identical to
the original.

Applied to `backbone`, `hand_backbone` (shape facts) and `hand_pose`
(`--assume then`).

### 3. `half_matmul.py` — the 664 MB projection

`mhr_plain` carries one `[3000, 55317]` weight that feeds a GEMV running at
~300 GB/s against a ~800 GB/s card: the cost is the read, so half the bytes is
half the time. Only that weight is converted (664 → 316 MB); each consumer is
wrapped in `Cast → MatMul → Cast` so the rest of the graph stays fp32. In the
merged loop the weight is shared by all six iterations, so the conversion is paid
once.

Applied to `body_loop` and `hand_loop`, weight `mhr/onnx::MatMul_3654`.
Accuracy: `it5/norm/token_out` relative error 4.4e-5, cosine 1.00000000.

### 4. `merge_sam_graphs.py` — unroll the decoder loop

The decoder is six iterations of
`(layer, norm, head_front, mhr, head_tail, camera_project)` with a
`keypoint_update` between them and a feedback edge. ONNX `Loop`/`If` is what the
abandoned merged graph tried and does not load; unrolling instead copies each
iteration's nodes under its own names — straight-line, no control flow — and
shares every initializer, so the body model is still stored once.

This is what turns 41 `session.Run` calls per frame into one. It is a *stage*
(17), not part of `optimize`, because it reads the individual graphs.

**Not applied, and why:** the VGGT graph keeps its four `If` nodes. Resolving and
capturing it was measured at 0% gain (7.6 s is real tensor traffic), so the extra
rewrite buys nothing and adds risk.

## TensorRT engine caches

The services can run four graphs on TensorRT in fp16 instead of fp32 CUDA. Engine
building happens on first use and takes tens of seconds, so the caches are
shipped:

```
models/graphs/sam/trt_cache/       backbone, hand_backbone, token_init
models/graphs/hamer/trt_cache/     hand_pose
models/graphs/trt_cache/           yolov8x
```

They are **bound to the GPU architecture** (`sm89` for the RTX 4090) and to the
TensorRT version that built them. A cache from another card or another TensorRT
is not a problem — ONNX Runtime rebuilds it — but the first run after a change
pays the build cost again.

The caches are enabled in `dist/.env`, together with the loader path TensorRT
needs:

```
LD_LIBRARY_PATH=<repo>/.venv/lib/python3.10/site-packages/tensorrt_libs
SAM_TENSORRT=backbone.onnx,hand_backbone.onnx,token_init.onnx
HAMER_TENSORRT=1
DETECTOR_TENSORRT=1
```

Without the `LD_LIBRARY_PATH` line TensorRT **silently** falls back to the CUDA
provider — the only trace is in the individual service logs. Setting any of the
three variables to `0` turns that path off and returns to fp32 CUDA.

`body_loop`, `mhr_plain` and the VGGT graph are deliberately not on that list:
the TensorRT parser cannot build engines for graphs that size (measured: 15 to
60 minutes at the default builder level, then no output).

## Verifying the install

```sh
python3 native_engine/export/convert.py verify --models dist/models
```

It checks, for all 18 graphs the engine loads:

- **input names** — the services bind inputs by name, so a renamed input is a
  hard failure at run time
- **output names/arity** — informational; the services read outputs by index
- **Atan / If counts** — must be zero in the graphs the rewrites touch
- **fp16 initializer counts** — a sanity signal that the fp16 stages ran

A clean install prints one row per graph and `all 18 graphs match the engine's
contract`.

For a tiny graph without ONNX Runtime installed,
`native_engine/tools/onnx_io.py <model.onnx>` prints inputs, outputs, node count
and the op histogram using only the standard library.

## Numerics

**This pipeline is not bit-reproducible with itself.** The MHR `ScatterND`
accumulation order is not fixed, so two runs of the same configuration differ.
Never use "identical to last time" as the acceptance test; compare against the
measured noise floor:

| Comparison | token cosine | max abs token | joint angle median | p99 | max |
|---|---|---|---|---|---|
| same configuration, two runs (noise floor) | 0.99992 | 0.37 | **0.062°** | 1.00° | 7.27° |
| fp32 vs the full fp16 chain | 0.99993 | 0.35 | **0.155°** | 2.69° | 32.1° |

Joint angles come from comparing **rotation matrices**, never Euler angles: the
same pose can be written `(x,y,z)` or `(x+180,180−y,z+180)`, which has produced a
false "124° maximum difference" before.

Other usable thresholds:

- SAM tokens against torch: cosine 0.998–0.9999 is equivalent
- camera translation: 4 mm maximum was judged negligible
- `place: residual mean`: 0.018262 (fp32) vs 0.018198 (fp16)

## Common tasks

**Rebuild one model.** Re-run just that stage and reinstall:

```sh
python3 native_engine/export/convert.py torch   --tree ../torchref --only sam-body-pieces
python3 native_engine/export/convert.py install --tree ../torchref
python3 native_engine/export/convert.py optimize
python3 native_engine/export/convert.py verify
```

**Change a graph the rewrite covers.** The rewrites act on the installed copy, so
a fresh install of an un-optimized graph must be followed by `optimize` again.

**Re-derive the two-hand backbone after a backbone change.** Re-run stage 16
(`--only sam-hand-backbone --force`) and then the merge and the rewrites.

**Rebuild the TensorRT caches.** Delete the `trt_cache` folder and run the
pipeline once; the first frame of each stage pays the build.

**Regenerate the manifest.** `--only sam-manifest` rewrites
`onnx/sam/manifest.json`, which is the contract the development probes read.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Unexpected Python version for flow` | Run through `convert.py`, or `export RGB_MOCAP_SKIP_RUNTIME_CHECK=1`. |
| `no export directory in the reference tree` | `--tree` points at the wrong folder; it must contain `native_engine/export/`. |
| A graph loads and produces wrong numbers | Usually a truncated file from a full disk, or an `onnx.load(..., load_external_data=False)` save that dropped the weights. Re-export with space available. |
| `AttributeError: 'X' object has no attribute 'modules'` | `torch.onnx.export` needs an `nn.Module`; wrap the module instead of a plain callable. |
| Dangling empty inputs in an export | The tracer dropped a tensor used only by `Shape`. `repair_shape_only_inputs` in `sam_export_hand_front_pair.py` substitutes a zero block; empty inputs on `Clip`, `Resize`, `Pad`, `Split` are legal optional inputs. |
| fp16 conversion yields an empty graph | Shape inference gives up on the large ViT; `sam_export_fp16.py` retries with `disable_shape_infer=True` and an expanded op block list. |
| `Duplicate definition of name` after whole-graph fp16 | The graph already carries the `half_matmul` casts. Do not combine the two; keep the single-weight surgery. |
| An `If` survives `resolve_if` | Its condition is data-dependent or not shape arithmetic. `--assume then\|else` forces a branch, but verify against the original with a real input first. |
| Out of memory while merging | The merged loop is a big graph; `DisableMemPattern()` is what keeps ORT from asking for a single enormous buffer at run time, and it is already set in the services. |

## Snapshot policy

`native_engine/export/torch/` is a byte-identical snapshot of the reference
tree's `native_engine/export/`, plus `sam_export_body_pieces.py`, which the
reference tree lost. `convert.py torch` copies the snapshot into the reference
tree before running, so the two cannot drift, and a checkout of this tree alone
documents exactly which exporter produced each artifact.

To pick up a change made in the reference tree, copy it back into the snapshot
explicitly — do not let the two diverge silently.
