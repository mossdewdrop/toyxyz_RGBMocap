# RGB MoCap — native C++ engine

Turns a video into editable human animation. The whole application is C++: a
browser front end served by `mocap_server` (loopback by default), and a set of
ONNX Runtime services that run the FlowHMR reconstruction, motion correction and
export chain. One source tree builds for Windows and Linux. No Python is needed
at run time — the one exception is the optional Blender project export, which
runs scripts inside Blender's own interpreter (see
[Blender integration](#blender-integration)).

> **Scope: only the FlowHMR path is ported.** This tree implements one
> reconstruction pipeline end to end — FlowHMR with its detection, VGGT camera,
> SAM body/hand features, HaMeR finger pass, motion correction and BVH/FBX export.
> The upstream models ExMR, GVHMR, MAMMA, PromptHMR and PEAR, and the add-ons HTD
> Refine, FootMR and HandFlow, are not part of this port; the workspace keeps
> their controls in place, disabled, with a translated note. See
> [What is not ported](#what-is-not-ported).

## Origin and provenance

**This tree is a fork of [toyxyz_RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap.git).**
The upstream project is the Python desktop application of the same name; this
fork reimplements it natively, keeping the pipeline and the user interface — one
clip in, a reconstructed, corrected, retargeted and exported animation out — and
replacing the Python runtime with C++ and ONNX Runtime.

| | |
|---|---|
| Upstream | [toyxyz_RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap.git) — the Python original |
| This tree | the native C++ port, maintained as the clean release build |
| Development copy | a separate working tree of the same code, used for day-to-day testing; it holds the upstream clone, the local runtimes and the model store, none of which belong in a release |
| Reference implementation | `_legacy_python/` — a copy of the upstream application, kept only for the parity checks in `native_engine/tools/check_*_cpp.py`. Nothing in it runs in the shipped application |
| Model weights | none in this repository — obtain each one yourself and convert it, see [Models are not shipped](#models-are-not-shipped) |

What is inherited from upstream: the reconstruction, correction, retargeting and
export algorithms; the browser UI and its behaviour; the third-party research
code under `third_party/`; and the pretrained weights the ONNX graphs are
converted from. What this fork adds: the C++ engine and services, the ONNX graph
export and the rewrites that make it fast, and the native packaging.

## Why this fork exists

The upstream application is a desktop tool: a Qt window that drives Python
workers. This fork re-cuts the same pipeline for a machine that other machines
and other people reach.

- **A server instead of a window.** `mocap_server` owns the projects, the job
  queue and the pipeline; it can bind a LAN or loopback address, run headless on
  a workstation with the GPU, and keep working while the page is closed. There is
  no desktop shell to port and no Qt dependency in the build.
- **An HTTP/JSON API for everything the page can do.** The workspace is an API
  client, not a special case: upload, options, stages, takes, hands, correction,
  export, preview, models and jobs are ordinary endpoints
  (see [Serving over HTTP](#serving-over-http)). Anything the browser can do, a
  script can do.
- **A static web front end instead of a native UI.** `web/` is plain HTML, CSS
  and JavaScript served from the installation, with no build step and no
  framework runtime. The layout, the timeline editing, the viewport renderer and
  the eight translations follow the original window, so nothing has to be
  relearned.
- **No Python at run time.** The reconstruction, correction, retargeting and
  export code runs in C++ against ONNX Runtime graphs. Nothing in the installation
  is an interpreter or a package tree: the desktop build's three runtimes
  (≈ 1.7 GB) and its 4.8 GB torch overlay have no counterpart here, and no stage
  pays an interpreter import (`import torch` alone is 0.96 s on a current
  workstation). The only remaining interpreter is Blender's own, and only when a
  portable `.blend` bundle is requested.
- **Native numerics on the same graphs.** Every network is converted once, the
  graph is rewritten where ONNX Runtime leaves performance on the table, and the
  services keep the GPU busy with pipelined frames; see
  [Performance](#performance) for what that measures to.

The costs are stated plainly: converted ONNX graphs are a user step (none are
shipped here), the engine needs the CUDA build of ONNX Runtime, and the
non-FlowHMR models, the desktop import/retarget workflow and a native window are
not part of this tree.

## Licensing

**The code and documentation in this repository are MIT** — see
[LICENSE](LICENSE), copyright 2026 RGB MoCap contributors. The same MIT grant
covers the original upstream code this fork derives from.

That grant does **not** extend to model weights, registered body models,
third-party research code or any upstream-derived material. Those keep their own
terms, wherever they live. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) is the
full notice file; the components that matter for this tree are:

| Component | Where | License / condition |
|---|---|---|
| [FlowHMR](https://github.com/flowhmr/flowhmr) | `third_party/FlowHMR/` | Apache-2.0 ([LICENSE](third_party/FlowHMR/LICENSE)) |
| [Kimodo MotionCorrection](https://github.com/nv-tlabs/kimodo) | `third_party/KimodoMotionCorrection/` | Apache-2.0 ([LICENSE](third_party/KimodoMotionCorrection/LICENSE)) |
| [OSNet](https://github.com/KaiyangZhou/deep-person-reid) | `third_party/OSNet/` | MIT ([LICENSE](third_party/OSNet/LICENSE)) |
| [Eigen](https://eigen.tuxfamily.org/) | `third_party/eigen/` | MPL2 ([COPYING.MPL2](third_party/eigen/COPYING.MPL2)) |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) / [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body) | vendored under FlowHMR | SAM License; the fork's own contributions are MIT |
| [DINOv3](https://github.com/facebookresearch/dinov3) | vendored under FlowHMR | DINOv3 License |
| [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) | vendored under FlowHMR | FAIR Noncommercial Research License |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | vendored under FlowHMR | Apache-2.0 |
| [HaMeR](https://github.com/geopavlakos/hamer) | via the export chain | MIT source; weights keep provider terms |
| [Ultralytics YOLO](https://www.ultralytics.com/license) | detector graph | AGPL-3.0 by default, or a separate provider agreement |
| SMPL / SMPL-X / SMPL-H / MANO | not bundled | registered body models; obtain under your own agreement, no public redistribution |

**Weights are not in this repository, and a release is not automatically
distributable.** Redistributing a build means satisfying each of the terms above
at once: the AGPL-3.0 detector, the noncommercial-research weights (SAM 3D Body,
DINOv3, VGGT-Omega), and the registered body models all constrain a combined
distribution in different ways. The MIT grant here resolves none of that, and
keeping a component in a separate process does not change its license. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the retained notices and
provider terms.

## Installed layout

`build.cmd` (Windows) or `build.sh` (Linux) lays the application out in `dist/`.
The front end and the libraries it loads share one folder; the inference engine,
the models and the web assets sit beside it:

```
dist/
  RGBMoCap.cmd  the launcher on Windows (server + browser); RGBMoCap.sh on Linux
  bin/       mocap_server, the ONNX Runtime library and its providers
  engine/    inference services (detector, reid, sam, flow_dit, vggt, hamer)
             and the pipeline stages (people_stage, flowhmr_project, correct_flow,
             export_flow, export_mesh, make_take, probes)
  models/    graphs/*.onnx, body_models/smplh/neutral/model.npz,
             yolo/, reid/
  data/      engine data: flow/decode_stats.npz, sam/constants.bin
  web/       the static front end
```

Start it by double-clicking `RGBMoCap.cmd` in `dist/` (or running
`dist/RGBMoCap.sh`), or from a shell:

```cmd
dist\RGBMoCap.cmd
dist/bin/mocap_server --root dist
```

The launcher runs `bin/mocap_server` with `--root dist`, so the page is served
from the installation; keep the process running while the app is in use.
Arguments are passed straight to the server (`RGBMoCap.cmd --port 9000`). The
server prints its URL and `--root` defaults to the folder that contains
`web/index.html`, found from the executable's location. `MOCAP_LISTEN` and
`MOCAP_PORT` in `.env` decide the bind address and port, which is how a server on
a LAN machine is published (see [docs/configuration.md](docs/configuration.md)).

## Serving over HTTP

One process serves both the page and the API: `bin/mocap_server --root dist`.
It listens on loopback by default; `MOCAP_LISTEN` and `MOCAP_PORT` in `.env`
publish it to a LAN or behind a reverse proxy (recipes in
[docs/configuration.md](docs/configuration.md)). The API is plain JSON over
HTTP with no authentication layer of its own — put it behind your own proxy or
VPN before exposing it.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | version, execution provider and readiness probe |
| `GET /api/projects`, `POST /api/projects` | list projects; upload a clip and create one |
| `GET/DELETE /api/projects/<ref>` | manifest, and retire a project (moved to `.trash`); `<ref>` is an id or `<id>/takes/<window>` |
| `POST /api/projects/<id>/{open,copy,trim,workspace}` | workspace selection, project copy, take trimming, served workspace files |
| `POST /api/projects/<id>/{person,take}` | follow a different actor; select or create a take |
| `GET/POST /api/projects/<id>/{contacts,correction,hands,options}` | timeline contacts, correction settings, the HaMeR switch, FlowHMR options — each reads and writes the same resource |
| `POST /api/projects/<id>/{export,preview}` | BVH/FBX export; preview video encode |
| `GET /api/projects/<id>/{log,people/<n>/thumbnail.png,blend.zip}` | run log, person stills, the portable Blender bundle |
| `GET/POST /api/jobs`, `DELETE /api/jobs/<id>` | start a chain (optionally from a stage), poll, cancel |
| `GET /api/models`, `GET /api/assets` | model store status; clips, assets and settings |
| `GET/POST /api/settings`, `POST /api/shutdown` | `.env` settings; clean shutdown |

A job names the project and the stage to start from (`people`, `detect`,
`flowhmr`, `hands`, `correct`, `export`, `blend`); the server runs the chain in
order, reports progress per stage and reports the peak VRAM each stage put on the
card (`vram.stages`), so a caller polls one resource instead of orchestrating
stages. Jobs are queued one at a time — two chains would need two sets of GPU
services at once.

Media is streamed, not buffered: a project file is sent from disk in 256 KiB
chunks with `Accept-Ranges` and an `ETag`, so a 2 GB export costs the server the
same memory as a 2 KB one, `If-None-Match` answers 304, `If-Range` naming another
version sends the whole file, and a client that leaves halfway stops the reads with
it. `preview.mp4` is written as `preview.partial.mp4` and only takes its name when
the encoder finishes, so a request that arrives mid-encode gets 409 rather than a
truncated file.

## What the app does

The page is one project per window, laid out like the desktop original: a File/Help
menu bar, the **Movie Clip** panel (source video with tracking overlays and the
People strip), the **3D Viewport** (bone overlay, view presets, floor/correction
floor/motion path/lock/name/follow toggles), the **Timeline** (frame ruler, video
row with trim grips, motion row and four contact rows) and the right sidebar
(model, FlowHMR settings, Motion Correction, resources, models, actions), with a
status bar and a collapsible console at the bottom.

- Reconstruct one or several people from a clip with FlowHMR, then track and
  reconnect identities across the take.
- Preview the reconstructed body surface and skeleton next to the source clip,
  with the contact segments drawn on the timeline.
- Editing on the timeline follows the original: drag an empty contact row to add a
  lock, drag its edges to resize, double-click for a short lock, Delete removes it,
  Ctrl+Z / Ctrl+Y undo and redo, wheel zooms and Shift+wheel pans, and the trim
  grips on the video row cut a take. Every edit is written to the project.
- Choose the correction options per project: enable/disable, preset, flat or
  multi-level, foot and hand locking, automatic or manual floor height and pelvis
  offset. Apply Correction re-runs only that stage.
- Follow a different person without re-detecting, retry a failed stage, and read
  the run log from the console.
- HaMeR finger refinement as the optional `hand_refine` stage: both hands are
  cropped from every frame with the boxes the SAM stage saved, the native service
  returns fifteen rotations per hand, and the smoothed result is merged into the
  prediction before correction. The FlowHMR settings switch turns it on or off
  (on by default); the motion chain then reuses the refined prediction.
- Export BVH as the plain skeleton or the Character Studio flavour (3ds Max
  Biped), optionally led by a T-pose frame, placed at the origin, or with a
  symmetric rest pose (paired limbs averaged and mirrored, central chain
  straightened); switching an option re-exports without touching the motion.
- Export binary FBX 7.4 from the same pass: the skeleton, its bind pose and the
  hips translation plus per-bone rotation curves. Both files describe one take,
  so a project always carries `motion.bvh` and `motion.fbx` together. The bones
  keep the BVH's world-aligned rest frames instead of the reference's registered
  neutral frames — the export chain has no preview pass to derive that conversion,
  and matching the BVH keeps the two files describing the same pose.
- Export the preview video: File ▸ Export Preview… composes the clip and the
  viewport side by side, frame by frame, and the server encodes an H.264 MP4 with
  the OS encoder (no external ffmpeg). If the browser cannot decode the clip, the
  export falls back to the viewport alone.
- The interface is translated into English, Chinese, Japanese, Korean, Italian,
  German, French and Spanish. It follows the system language, and Help ▸ Language
  switches it; `?lang=xx` forces one. Controls the C++ engine cannot serve stay in
  place, disabled, with a translated note.

### Blender integration

Today a take leaves the app as BVH or FBX (skeleton, bind pose, hips translation
and per-bone rotation curves), with the T-pose, origin and symmetric-rest options
of the original.

Portable `.blend` bundles ship as well: the skeleton, the source video, the shared
camera and — on request — the person's body skinned to that skeleton, in one file.
Those builder scripts run inside Blender (`bpy` comes from Blender itself, so the
app still needs no Python installation of its own); the engine prepares the bundle
and invokes Blender headless. The export dialog carries two project options: include
the skinned mesh, and put every checked person in one project. The exact bundle
layout, scene contents, options, failure handling and build order are in
[docs/blender-export.md](docs/blender-export.md).

The pipeline stages run as separate processes, one per stage, with progress
reported to the page. Each stage's output lives in the project folder, so a
failed run can be resumed instead of restarted. One run happens at a time: a job
started while another is running waits in the queue, because two chains would
need two sets of GPU services at once.

## Requirements and dependencies

- 64-bit Windows 10/11 or a current Linux distribution, and a compatible NVIDIA
  GPU with a current driver.
- **CUDA and cuDNN from your own installation.** Nothing CUDA-shaped is in this
  source tree. On Windows the services look for the runtime DLLs in `CUDA_PATH`,
  under `C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\`, and under
  `CUDNN_HOME` / `C:\\Program Files\\NVIDIA\\CUDNN\\` (including the versioned
  `bin\\<cuda>` subfolders the cuDNN installer creates); on Linux they search
  `CUDA_HOME`, `/usr/local/cuda*`, the distribution's library folder and the
  inherited `LD_LIBRARY_PATH`. A `runtime_cuda/` folder beside `bin/` is searched
  first if you prefer to keep private copies. `cuda_probe` reads GPU facts
  through NVML, which ships with the display driver.
- **ONNX Runtime** package built with the CUDA execution provider, matching the
  host's CUDA major version (`include/`, `lib/`, `bin/`). Unpack it as
  `sdk/onnxruntime/` or point `ORT_DIR` at it.
- **VRAM.** Every run reads the card through NVML and decides what to load: when
  SAM and VGGT do not both fit it loads them one after the other instead of
  overlapping, and it uses the lighter SAM graph set when that is what makes the
  stage fit. When even one service is too large the stage stops before loading a
  model and says how many GiB it needs and how many there are. An 8 GiB card
  completes the chain with the per-iteration SAM graphs; `MOCAP_VRAM_BUDGET`
  (decimal bytes) plans for a different size, which is how the small-card path is
  exercised on a large one.
- **Linux also needs ffmpeg** (`MOCAP_FFMPEG` or on `PATH`) and the libavcodec,
  libavformat, libavutil and libswscale development packages: they replace the
  Media Foundation decoder and the MP4 encoder the Windows build uses.
- Visual Studio 2022 with the C++ desktop workload (Windows), or GCC/Clang, and
  CMake 3.20 or newer.

### Third-party dependencies at a glance

| Dependency | Needed for | Where it comes from |
|---|---|---|
| ONNX Runtime, CUDA execution provider | build and run | you supply the package (`sdk/onnxruntime/` or `ORT_DIR`) |
| CUDA runtime, cuDNN | run | your driver installation |
| Media Foundation | run on Windows | part of the OS |
| ffmpeg, libavcodec / libavformat / libavutil / libswscale | build and run on Linux | the distribution |
| Eigen (MPL2) | build — sparse algebra in the correction solver | vendored in `third_party/eigen` |
| Kimodo MotionCorrection (Apache-2.0) | build — the trajectory solver, linked as a static library | vendored in `third_party/KimodoMotionCorrection` |
| FlowHMR and its vendored research code — SAM 3D Body, Fast SAM 3D Body, DINOv3, VGGT-Omega, YOLOX | conversion and parity checks only; the engine loads the converted graphs | vendored in `third_party/FlowHMR` |
| OSNet (MIT) | the ReID exporter | vendored in `third_party/OSNet` |
| Blender | optional, run time | your own Blender install; only for portable `.blend` bundles |
| torch, onnx, onnxconverter-common, ultralytics, opencv-python | conversion only | a separate environment on the conversion machine (see [Models are not shipped](#models-are-not-shipped)) |

Nothing in the run-time path imports Python, links torch or ships a CUDA
toolkit. Licences and the redistribution conditions of the weights and the
vendored research code are in [Licensing](#licensing) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Build

```cmd
build.cmd [ORT_DIR]          REM Windows
./build.sh [ORT_DIR]         # Linux
```

`ORT_DIR` defaults to the `ORT_DIR` (or `ONNXRUNTIME_DIR`) environment variable,
then to `sdk/onnxruntime` beside the script. The script configures
`native_engine/build_gpu`, builds Release, and installs into `dist/`. The ONNX
Runtime library is copied next to both `bin/` and `engine/`, because each
executable loads it from its own folder (on Linux the executables also carry an
`$ORIGIN` run path). Configure fails with an explicit message when no package is
found. Both scripts also take `--target`, `--prefix`, `--build-dir` and
`--clean`; [docs/build.md](docs/build.md) is the full guide.

Model files are not built and not shipped — see
[Models are not shipped](#models-are-not-shipped). On Windows the install step
links each `models/<name>` folder that already exists beside the source tree, so a
development tree with the graphs in place produces a runnable `dist/` without
copying them; `-DMOCAP_LINK_MODELS=OFF` turns that off.

## Models are not shipped

**This repository contains no model weights of any kind** — neither the source
checkpoints nor the converted ONNX graphs. Every network the engine loads is
something you obtain and convert yourself, because none of these weights may be
redistributed here:

| What you need | Where it comes from | Used for |
|---|---|---|
| FlowHMR checkpoint + config | the upstream FlowHMR release | the motion denoiser |
| SAM 3D Body (or Fast SAM 3D Body) checkpoint | the provider's release | body/hand features, MHR parameters |
| VGGT-Omega 512 | the provider's release | scene camera |
| HaMeR checkpoint + MANO mean parameters | the HaMeR release | the finger pass |
| YOLOv8x, OSNet x0.25 | the Ultralytics / deep-person-reid releases | detection and re-identification |
| SMPL-H neutral, MANO right | registration at the provider's site | body surface and finger model |

Each of those keeps its own licence; check the terms before you rely on a
converted store (see [Licensing](#licensing) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

Conversion is one offline pass, driven from this tree:

```sh
python3 native_engine/export/convert.py all --tree ../torchref
```

`--tree` points at a reference checkout that holds the upstream Python
implementation, the source weights and a torch environment; `convert.py` copies
its exporter snapshot and the `proto/` module wrappers those exporters import
into that tree, runs the exports in order, rewrites the graphs the engine needs,
installs the result into `models/` and checks what will actually load. The engine
refuses to start a chain without the graphs and names the missing file, so a
half-converted store fails loudly instead of silently.
[docs/model-conversion.md](docs/model-conversion.md) is the full guide: the
per-graph list, the pinned exporter versions, the rewrites (fused attention,
the Atan/Asin replacement, fp16 backbones), the TensorRT caches and the numerics
each step costs.

Two practical notes: conversion needs `torch`, `onnx`, `onnxconverter-common`,
`ultralytics` and `opencv-python`, which is a heavier environment than the engine
itself ever needs; and the converted store is larger than the checkpoints it came
from (see [Footprint](#footprint)), so budget disk on the conversion machine, not
on the serving machine.

## Performance

Single-run observations, not a benchmark suite: one 1080p clip per table, page
cache warm, one RTX 4090 24 GB, the same tracking boxes for both sides, and the
reference run is the upstream Python pipeline on torch 2.14.1 + CUDA 13. Stage
times are wall clock for the whole stage, so each row carries its own model or
checkpoint load; they are end-to-end stage costs, not kernel benchmarks.

### Motion chain, 300-frame clip, no TensorRT caches

| Stage | Reference (Python + torch) | This engine |
|---|---:|---:|
| VGGT scene camera, 101 views | 17.6 s | 23.0 s |
| SAM body and hand features, 300 frames | 25.0 s | 47.3 s |
| FlowHMR denoise (20 Euler steps) + decode | 6.5 s, 4.6 s of it checkpoint load | 2.4 s, with the graph load overlapped by the camera stage |
| HaMeR finger pass, both hands × 300 frames | 10.1 s | 4.3 s |
| chain without the finger pass | ≈ 49 s | ≈ 73 s |
| chain with the finger pass | ≈ 59 s | ≈ 77 s |

What the rows say, without rounding in the fork's favour:

- The finger pass is the native win (2.3×), and the Euler integration itself is
  at parity (1.9 s of stepping on the torch side once its load is excluded).
- The SAM graph is where the native path trails by default: the torch fast-SAM
  path batches frames more aggressively than the fused service. With the opt-in
  caches below, the same stage drops below the torch cost.
- The VGGT camera stays roughly 1.3× slower; the vendored attention export is the
  remaining gap, and `docs/sam-batch-reexport.md` records what was tried.

### With the opt-in TensorRT fp16 caches, 1000-frame clip

| Stage | This engine | Reference |
|---|---:|---:|
| people (detect + track) | 13 s | not measured |
| scene camera | 11.2 s | not measured |
| SAM features | 69.7 s (≈ 70 ms/frame) | ≈ 83 ms/frame observed in the 300-frame run above |
| HaMeR finger pass | 8 s | not measured |
| whole chain (people → export) | 120 s | 111 s for the reference's corresponding FlowHMR stage |

The caches are built at first run from the same graphs; the cost is numeric
noise. Two runs of the unmodified chain differ by a median 0.062° in the exported
rotations (p99 1.0°, max 7.3°); fp32 against fp16 differs by 0.155° (p99 2.7°,
max 32°). Set `SAM_TENSORRT=0 HAMER_TENSORRT=0 DETECTOR_TENSORRT=0` for the
strictest numbers. The whole chain figure comes from the optimization pass on
this clip, which started at 479 s — the wins there were graph rewrites and
pipelining, not the GPU; [docs/sam-batch-reexport.md](docs/sam-batch-reexport.md)
has the record.

### Footprint

| Component | Upstream desktop app | This engine |
|---|---|---|
| Interpreter and packages | `runtime` + `runtime_flow` + `runtime_gui` ≈ 1.7 GB, plus a 4.8 GB torch overlay for the tools that still need it | none |
| Application code and libraries | ≈ 0.7 GB (the native services under `native_engine/gpu_run`) | `bin/` 656 MB + `engine/` 664 MB + `web/` 0.5 MB + `data/` 11 MB ≈ 1.33 GB, of which 674 MB is the ONNX Runtime CUDA provider, carried next to each executable |
| Model store | source checkpoints ≈ 11.8 GB (FlowHMR 8.6 GB, HaMeR 3.2 GB) | converted graphs ≈ 15 GB (SAM 5.2, VGGT 4.5, HaMeR 2.7, FlowHMR 1.85, YOLO 0.26, SMPL-H 0.08) |
| Per-stage startup | an interpreter import before any work — `import torch` alone is 0.96 s on this machine | a service process; the graphs load once per resident service, not once per stage |

A development store that also keeps fp32 graph backups, the alternate VGGT
graph and the TensorRT caches reaches about 47 GB; none of that is needed on the
serving machine beyond the graphs the engine loads.

### VRAM

A stage keeps its service resident for as long as it runs and stops it afterwards,
so the card is given back between stages. Measured on an 8 GiB laptop card as the
peak the device reported during each stage minus what the desktop was already
using (`vram: <stage> peak N MiB of T MiB (idle I MiB)` in the job log, and
`vram.stages` in `GET /api/jobs`):

| Service | Resident |
|---|---:|
| `sam_service`, per-iteration graphs | 5.3 GiB |
| `vggt_service`, 12 sampled views | 5.7 GiB |
| `hamer_service` | 3.1 GiB |
| `detector_service` + `reid_service` | 0.9 GiB |
| `flow_dit_service` | under 5.3 GiB — never the peak of its stage |

SAM and VGGT cannot both be resident on 8 GiB, so the FlowHMR stage loads them one
after the other there and overlaps them on a card with room for both. The numbers
above are what that decision is made from; they are constants in
`native_engine/src/vram.cpp` and are only used to choose an order.

## Source map

```
docs/                 design notes: build, model conversion, Blender export,
                      configuration, roadmap
build.cmd | build.sh  configure, build and install into dist/
check.cmd             run the Python-parity checks (development, Windows)
native_engine/src/    the engine: server, services, pipeline stages, maths
                      (`platform.cpp` holds what differs between Windows and Linux)
native_engine/tools/  pipeline executables, probes, graph rewrites, parity checks
native_engine/proto/  module wrappers the model exporters import (torch
                      re-statements of the MHR body model, the SAM head pieces)
native_engine/export/ model conversion driver + a snapshot of the exporters,
                      copied with proto/ into the reference tree
web/                  static front end (HTML/CSS/JS, no build step)
data/                 engine data files the model conversion installs (not committed)
third_party/          Eigen, the Kimodo motion-correction solver,
                      and the FlowHMR / OSNet reference sources
sdk/                  downloaded third-party packages (ONNX Runtime)
_legacy_python/       the Python reference implementation, kept for validation
                      only — nothing here runs it
```

Notable pieces: `server.cpp` (HTTP, job chain, uploads, takes),
`services.cpp` (child-process clients, CUDA DLL search path), `project.cpp`
(receipts, atomic manifests, SHA-256), `correction.cpp` plus `correct.cpp` and
`motion_correction.cpp` (the banded Gauss-Newton solver), `mixamo.cpp` and
`export_bvh.cpp` (retarget and export), `smpl.cpp` (SMPL-H surface).

## Verifying a port

Every ported algorithm has a Python check script under `native_engine/tools/`
(`check_*_cpp.py`). Each one runs the C++ executable and compares numbers
against `mocap/` in `_legacy_python`, so validation needs a Python interpreter
and the reference tree; the application itself does not. `check.cmd` puts the
reference tree on `PYTHONPATH` and uses the bundled interpreter when it is there:

```cmd
check.cmd                          run every check and report the failures
check.cmd check_correct_cpp.py     run one
```

Most checks read one recorded project; `check.cmd` copies it from
`_legacy_python\projects\_native_sam_test` into `projects\` on first run so the
stage outputs land in this tree. It also points the reference detector and ReID
clients at `native_engine\build_gpu\Release` and `models\graphs`, which is what
the clean layout uses instead of the old `gpu_run` folders. A check whose extra
runtime is absent (the sole-geometry check needs torch and smplx) prints
`skipped` and exits 0.

`check_deploy_cpp.py` compares the build targets, the deployed executables and
the names the server spawns, which is what a clean install breaks on first.
`check_full_chain_cpp.py` is the only end-to-end one: it starts a job the way the
page does and asserts every stage, the BVH, the FBX, the preview surface and the
export receipt.

A full run is 81 checks, and they fall into five kinds:

- **numerical parity** with the reference implementation — video decode, detector,
  ReID, tracker, SAM tokens, the FlowHMR denoiser and decoder, the VGGT camera, the
  whole correction solver (13 scripts), retargeting, BVH/Biped export, FBX writing;
- **structural** where the stage itself is not reproducible — SAM (cosine over a
  token block) and HaMeR (orthonormality, masks, the merge) — because the GPU
  kernels and the two video decoders move the numbers by more than a tolerance;
- **route and job behaviour** through the server — upload, contacts, correction,
  export, hands, preview, log, takes, project admin, the job queue;
- **the workspace in a headless browser** — layout, the eight languages, timeline
  editing, the viewport renderer, upload by drag and drop;
- **the engine's own costs** — the card-aware residency plan and its early refusal
  (`check_vram_cpp.py`), and media responses that stream in bounded chunks with an
  `ETag` and an aborted download (`check_stream_cpp.py`).
`check_workspace_cpp.py` drives the page in a headless browser (layout, languages,
timeline editing), `check_i18n_cpp.py` compares the eight dictionaries with the
English one, and `check_project_admin_cpp.py` covers the project routes the
workspace uses (detail, thumbnails, rename, takes, copy).

## What is not ported

The engine runs FlowHMR end to end and exports BVH, FBX and a preview video. The
workspace keeps the original controls for everything the native engine cannot
serve in place, disabled, with a translated note:

- Other AI models (ExMR, GVHMR, MAMMA, PromptHMR, PEAR) and their add-ons
  (HTD Refine, FootMR, HandFlow), plus the 2D-analysis stage that belongs to GVHMR.
- Fast SAM, batching and hand-crop switches: the C++ FlowHMR service is one fused,
  batched, GPU-crop implementation, so the options are recorded and reported but do
  not change a run.
- Character import and retargeting. BVH and FBX export, the portable `.blend`
  bundle and its skinned body are there; bringing an outside rig in and retargeting
  it is designed but not built (see [Blender integration](#blender-integration)).
- Runs are queued one at a time, because two chains would need two sets of GPU
  services at once.

## Roadmap

Two follow-ups landed on 2026-11-18. **Task-scoped VRAM residency**: the FlowHMR
stage reads the card's budget, picks the SAM graph set and decides whether SAM
loads beside the camera solve or after it, refuses before loading anything when
even one service does not fit, and reports each stage's peak in the job log and in
`GET /api/jobs`. **Streaming media responses**: clips, previews and exports are
served from disk in bounded chunks with an `ETag`, so a request costs the same
memory whatever the file size, and a preview is only published once it is written.
What remains — per-layer SAM paging for cards under 5.3 GiB, a worker pool for
stalled downloads, and the measurements both decisions rest on — is in
[docs/roadmap.md](docs/roadmap.md).

## License

Original RGB MoCap code and documentation use the [MIT License](LICENSE).
Third-party components and model files retain their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Configuration

Everything an installation needs to know lives in `<install>/.env`: bind
address and port, whether it may leave loopback, where Blender and ffmpeg
are, and which Hugging Face mirror model downloads use. See
`docs/configuration.md` for the keys and for the LAN and reverse-proxy
recipes.
