# RGB MoCap — native C++ engine

Turns a video into editable human animation. The whole application is C++: a
browser front end served on loopback by `mocap_server`, and a set of ONNX
Runtime services that run the FlowHMR reconstruction, motion correction and
export chain. One source tree builds for Windows and Linux. No Python is needed at run time — the one exception is the optional
Blender project export, which runs scripts inside Blender's own interpreter (see
[Blender integration](#blender-integration)).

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
| Model weights | not in this repository. They are converted from the upstream checkpoints by `native_engine/export/`, see [docs/model-conversion.md](docs/model-conversion.md) |

What is inherited from upstream: the reconstruction, correction, retargeting and
export algorithms; the browser UI and its behaviour; the third-party research
code under `third_party/`; and the pretrained weights the ONNX graphs are
converted from. What this fork adds: the C++ engine and services, the ONNX graph
export and the rewrites that make it fast, and the native packaging.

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

## Requirements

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
- **Linux also needs ffmpeg** (`MOCAP_FFMPEG` or on `PATH`) and the libavcodec,
  libavformat, libavutil and libswscale development packages: they replace the
  Media Foundation decoder and the MP4 encoder the Windows build uses.
- Visual Studio 2022 with the C++ desktop workload (Windows), or GCC/Clang, and
  CMake 3.20 or newer.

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

Model files are not built — see [docs/model-conversion.md](docs/model-conversion.md).
Put them in `models/` as shown above. On Windows the install step links each
`models/<name>` folder that already exists beside the source tree, so a
development tree with the graphs in place produces a runnable `dist/` without
copying them; `-DMOCAP_LINK_MODELS=OFF` turns that off.

## Source map

```
docs/                 design notes: build, model conversion, Blender export, configuration
build.cmd | build.sh  configure, build and install into dist/
check.cmd             run the Python-parity checks (development, Windows)
native_engine/src/    the engine: server, services, pipeline stages, maths
                      (`platform.cpp` holds what differs between Windows and Linux)
native_engine/tools/  pipeline executables, probes, graph rewrites, parity checks
native_engine/export/ model conversion driver + a snapshot of the exporters
web/                  static front end (HTML/CSS/JS, no build step)
data/                 engine data files shipped with the app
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

A full run is 64 checks, and they fall into four kinds:

- **numerical parity** with the reference implementation — video decode, detector,
  ReID, tracker, SAM tokens, the FlowHMR denoiser and decoder, the VGGT camera, the
  whole correction solver (13 scripts), retargeting, BVH/Biped export, FBX writing;
- **structural** where the stage itself is not reproducible — SAM (cosine over a
  token block) and HaMeR (orthonormality, masks, the merge) — because the GPU
  kernels and the two video decoders move the numbers by more than a tolerance;
- **route and job behaviour** through the server — upload, contacts, correction,
  export, hands, preview, log, takes, project admin, the job queue;
- **the workspace in a headless browser** — layout, the eight languages, timeline
  editing, the viewport renderer, upload by drag and drop.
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
