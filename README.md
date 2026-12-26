# RGB MoCap — native C++ engine

Turns a video into editable human animation. The whole application is C++: a
browser front end served by `mocap_server` (loopback by default), ONNX Runtime
services for the learned stages, and native code for the rest of the pipeline —
FlowHMR reconstruction, the face pass, motion correction, character retargeting
and the export chain. One source tree builds for Windows and Linux. No Python is
needed at run time — the only interpreter is Blender's own, and only when a
portable `.blend` bundle is built or a character rig is read (see
[Blender integration](#blender-integration)).

> **Scope.** This tree implements the FlowHMR reconstruction path end to end —
> FlowHMR with its detection, VGGT camera, SAM body/hand features, HaMeR finger
> pass, face tracking, motion correction and BVH/FBX/VMD export — and the
> character side: importing a PMX or FBX rig, mapping it to the body, retargeting
> a take onto it, and carrying it into the Blender project. The upstream models
> ExMR, GVHMR, MAMMA, PromptHMR and PEAR, and the add-ons HTD Refine, FootMR and
> HandFlow, are not part of this port; the workspace keeps their controls in
> place, disabled, with a translated note. See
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
non-FlowHMR models and a native window are not part of this tree.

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
| [MMD Tools](https://github.com/UuuNyaa/blender_mmd_tools) | `third_party/character_import/mmd_tools/` | GPL-3.0 ([MMD_LICENSE.txt](third_party/character_import/MMD_LICENSE.txt)); installed beside the engine and enabled by the importer inside Blender |
| [OpenCC](https://github.com/BYVoid/OpenCC) | `third_party/character_import/opencc/` | Apache-2.0 ([OPENCC_LICENSE.txt](third_party/character_import/OPENCC_LICENSE.txt)); the pure-Python build MMD Tools imports for name conversion |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | `web/face_mesh.js` | Apache-2.0; only the 468-point face-mesh topology is carried |
| SMPL / SMPL-X / SMPL-H / MANO | not bundled | registered body models; obtain under your own agreement, no public redistribution |
| [SMIRK](https://github.com/georgeretsi/smirk) | `native_engine/tools/smirk_export.py` | MIT source; the checkpoint, and the exported `smirk.onnx` that bakes in its FLAME linear model, keep FLAME's terms and are never bundled |
| [FLAME](https://flame.is.tue.mpg.de) | optional face backend, not bundled | the licence you accept at registration governs use; the 2023 open model is CC-BY-4.0, the earlier FLAME2020 release keeps the original research terms |

**Weights are not in this repository, and a release is not automatically
distributable.** Redistributing a build means satisfying each of the terms above
at once: the AGPL-3.0 detector, the noncommercial-research weights (SAM 3D Body,
DINOv3, VGGT-Omega), the registered body models, and the GPL-3.0 character
importer, which travels as a separate Blender add-on and is not linked into the
engine. The MIT grant here resolves none of that, and keeping a component in a
separate process does not change its license. See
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
             and the pipeline stages (people_stage, flowhmr_project, face_track,
             correct_flow, export_flow, export_mesh, export_character_mesh,
             rig_import, rig_infer, retarget_rig, place_motion, make_take,
             hand_refine, vmd_export, npz_export, vrma_export, character_glb,
             face_arkit_export, refine_camera, blend_bundle, face_blend, probes),
             plus the Blender-side scripts and importer (rig_import.py,
             blend_export_scene.py, face_blend_scene.py, tpose_normalize.py,
             face_arkit_import.py, mmd_tools/, opencc/)
  models/    graphs/*.onnx, body_models/smplh/neutral/model.npz,
             yolo/, reid/
  data/      engine data the conversion installs: flow/decode_stats.npz,
             sam/constants.bin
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
| `GET/POST /api/characters[/<name>…]` | the shared character library — import a rig, list it, read and write its slot map, build a GLB, retire it; every project uses the same copy |
| `GET/POST /api/projects/<id>/characters/<name>/take` | retarget this project's motion onto a library character (its take lives in the project; `take.fbx` included) |
| `POST /api/projects/<id>/{export,vmd,preview}` | BVH/FBX export; VMD motion (and morph keys); preview video encode |
| `GET /api/projects/<id>/{log,people/<n>/thumbnail.png,blend.zip}` | run log, person stills, the portable Blender bundle |
| `GET /api/jobs`, `POST /api/jobs`, `DELETE /api/jobs/<id>` | start a chain (optionally from a stage), poll, cancel |
| `GET /api/models`, `GET /api/assets` | model store status; clips, assets and settings |
| `GET /api/presets`, `POST/DELETE /api/presets/<id>` | saved character cards — a rig, its slot map and a picture — reusable across projects |
| `GET/POST /api/settings`, `POST /api/shutdown` | `.env` settings; clean shutdown |

A job names the project and the stage to start from (`people`, `detect`,
`flowhmr`, `hands`, `face`, `correct`, `export`, `blend`); the server runs the
chain in order, reports progress per stage and reports the peak VRAM each stage
put on the card (`vram.stages`), so a caller polls one resource instead of
orchestrating stages. Jobs are queued one at a time — two chains would need two
sets of GPU services at once.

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
People strip), the **3D Viewport** (bone overlay, character takes, face overlay,
view presets, floor/correction floor/motion path/lock/name/follow and
texture-display toggles), the
**Rig Assembly** view (a character's skeleton in an orthographic front view, its
slots and presets), the **Timeline** (frame ruler, video row with trim grips,
motion row and four contact rows) and the right sidebar (model, FlowHMR settings,
Motion Correction, resources, models, actions), with a status bar and a
collapsible console at the bottom.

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
- The face pass runs with the motion chain when the FlowHMR `face` option is on,
  and can be started alone: `face_track` follows the face through the take and
  reduces its 478-point landmark set to 24 named channels — jaw open, side and
  forward, blink and squint per eye, gaze, head yaw/pitch/roll — into
  `face_params.npz`. The ARKit export writes the whole 52-name blendshape
  vocabulary — driving 28 of them, zero elsewhere, and narrowed to the names the
  supplied head actually has (reporting what it cannot show rather than writing a
  key that animates nothing); a rotation stays a pose and is never folded into a
  weight. Expression bones and MMD morph keys read the same channels.
- Trying the face deliverables in Blender without a recorded close-up:
  `python dist/engine/face_sample.py --out face_params.npz` writes a demo take
  (blinks, jaw, gaze, smile). From it `face_arkit_export --face face_params.npz
  --glb <head.vrm|head.glb> --out face_arkit.json` — a `.vrm` is a GLB — and
  `face_points_probe --in ... --out face_points.json`, `face_rig_export --out
  face_rig.json`. Keep them with the character file under one name
  (`anna_head.glb`, `anna_face_arkit.json`, `anna_face_points.json`,
  `anna_face_rig.json`, `anna_face_params.npz`): in Blender, Text Editor → Run
  Script opens the file browser, and **one pick is enough**. The document names the
  take — the part before the first `_` — and the run brings in the rest: the
  character file is imported (VRM/GLB/GLTF/FBX; a PMX needs MMD Tools first), the
  ARKit weights become shape-key animation on the head (the VRoid/PerfectSync head
  in `models/face/` carries all 52), and the rig run also builds the driver points
  and hangs the bones from the model's head bone. Each dialog's sidebar carries the
  options the command line takes, and a JSON older than its npz is reported as a
  take that has since been re-run. A refusal is reported in the dialog and Blender
  stays open; only a background run (`blender -b`) carries an exit code.
- One click, one file: the export dialog takes a head and returns a Blender project. The
  head is uploaded, judged against ARKit's 52 shapes, and — when it can show them — the
  project's own expression track is keyed on its shape keys, the driver points and the bone
  rig are built on top, and `face.blend` comes back ready to play. A head that cannot show
  the vocabulary is refused before Blender runs, with the names it lacks; a project with no
  face parameters is refused before that. `check_face_blend_route_cpp.py` drives the whole
  route and then opens the file it produced.
- The main export delivers the same thing in one project. The export dialog's
  character pick resolves an assembled character by its id (its model may live on
  a server-side path no browser can name), and a picked face head rides the same
  export into the bundle — bone-parented to the character's Head bone — while the
  character's own shape keys carry the expression track (a PMX's Japanese morphs
  are aliased onto their ARKit sources, so the match is by meaning, not by name).
  A whole-body model picked as a face head is refused, and a blend job whose
  character lost its model file fails loudly instead of degrading to a plain body.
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
- The camera travels with the animation. The tracked displacement is applied to
  the export scaled by a **camera travel** setting (0–100 %, default 100 — the
  reference's own translation scale) through the FBX, and through the VMD as
  `motion_camera.npz` placed beside the take; the export dialog chooses the take's
  tracked view or the shared scene camera. An independent COLMAP solve of the same
  clip lands on the same path (0.574 m against 0.594 m, 2.7 cm mean residual after
  one similarity alignment), so the travel is measured, not invented.
- Import a character: File ▸ Rig Assembly… takes an FBX, a PMX/PMD, a
  VRM/GLB/GLTF, or a `.zip` of
  the character's folder — a PMX points at its textures by a path beside the model,
  so a one-file upload cannot carry them and the archive is unpacked before the
  import; the unpacker judges the archive's name code page over the whole member
  set (Japanese MMD packs write cp932, Chinese repacks cp936), and a texture the
  page cannot decode — a PMX's `.tga` — is re-encoded as png on the way out.
  Characters live in a library shared by every project (`characters/` at
  the root, adopted from per-project folders by a one-time migration at start-up),
  so a rig is imported, mapped and assembled once and every project then selects
  and plays it without importing again; a re-import of the same name replaces it
  for all projects and asks first. The import runs inside Blender with the vendored MMD Tools add-on; it
  reads the file's own unit record (a file can label itself centimetres and hold
  metre-sized numbers), normalises a character that arrives outside 5 cm..20 m to
  metres, measures bone lengths from the joints when a joint-only FBX hands every
  bone the same default, and keeps UTF-8 bone names. IK targets, deform copies and
  dummies are not treated as limbs, and the glTF importer's hidden helper objects
  (an `Icosphere` that ships inside VRM files) are purged so they never reach a
  deliverable. A VRM whose rest is not a true T-pose — VRoid shoulders droop 8° —
  is levelled to a true T-pose on import, the per-joint rotation recorded in
  `rig.json`, because the rest reaches everything that preserves it: the take's
  OFFSET chain, the blend bake and the page bind would each keep the droop.
- Assemble it: the rig panel lists the slots down the chains rather than as one
  flat column — hips carry the spine and the legs, the spine carries the neck and
  the arms, hands have their own pages — fills in what geometry can prove and
  leaves the rest to the operator, who can click a bone, type its name or walk the
  list in order. An edit is written back to the library quietly; a finished map
  can be saved as a preset card (rig, slot map and a picture), so the character
  can be added again after it is retired or re-imported on another machine.
- Retarget: a take is built where it is watched — when the character is selected
  or played — and only when it is missing or stale. Fingers come from the hand a
  name claimed, not from the end of a chain that stops on twist bones; the ankle
  is not re-aligned to the source (the shoe is modelled flat at the model's own
  rest, and aligning it to SMPL's pitched it nose-up by 13°). The BVH is written
  before the FBX, so a retarget that fails afterwards cannot cost the operator the
  motion; on the true positions BVH and FBX agree to 1.5e-6 m.
- Character foot lock (the correction panel's **Character Foot**, off by default):
  after the transfer, each planted foot is pinned on the character's own legs — the
  correction's stances as timing, the character's skinned soles as geometry — so a
  rig whose proportions differ from the actor's no longer slides while a foot is
  planted (measured 0.7–2.8 cm a frame before, 0.00 after, with no snap on release).
  It needs the correction's result; the take is rebuilt the next time the character
  is played.
- Export VMD for MMD: the take and the camera are resampled onto the 30 Hz clock
  (a 25 fps clip is not refused), the model's own foot IK is muted and bones it
  cannot express are refused instead of silently dropped; with `--face` the face
  channels become morph keys under the model's own names. A Blender project can
  also carry the imported PMX instead of the recorded surface: the model, a take
  solved from the same BVH, and one Copy Transforms constraint per bone.
- Export the preview video: File ▸ Export Preview… composes the clip and the
  viewport side by side, frame by frame, and the server encodes an H.264 MP4 with
  the OS encoder (no external ffmpeg). If the browser cannot decode the clip, the
  export falls back to the viewport alone.
- The interface is translated into English, Chinese, Japanese, Korean, Italian,
  German, French and Spanish. It follows the system language, and Help ▸ Language
  switches it; `?lang=xx` forces one. Controls the C++ engine cannot serve stay in
  place, disabled, with a translated note.

### Blender integration

Today a take leaves the app as BVH, FBX or VMD (skeleton, bind pose, hips
translation and per-bone rotation curves; the VMD resampled onto MMD's 30 Hz clock
with the camera and, on request, morph keys), with the T-pose, origin and
symmetric-rest options of the original.

Blender is also where a character is read. `rig_import` starts Blender headless
with `rig_import.py`, which enables the vendored MMD Tools add-on from the folder
beside the engine — nothing has to be installed into the user's Blender profile —
imports the PMX, FBX or VRM/GLB and writes the rig descriptor the mapper and the
assembly panel work from. The same invocation keeps UTF-8 bone names intact, which
is what MMD rigs need, and levels a non-T rest to a true T-pose (`tpose_normalize.py`,
shared with the blend export so driver and model rests agree per bone).

Portable `.blend` bundles ship as well: the skeleton, the source video, the shared
camera and — on request — the person's body skinned to that skeleton, an imported
character driven by the same motion (its own shape keys carrying the expression
track when it has them), and a separately picked face head mounted on the
character's head, in one file.
Those builder scripts run inside Blender (`bpy` comes from Blender itself, so the
app still needs no Python installation of its own); the engine prepares the bundle
and invokes Blender headless. The export dialog carries two project options: include
the skinned mesh, and put every checked person in one project; with the GNM face
backend it also offers the GNM head mesh and a test Rigify Human skeleton (the
ARKit track keyed onto its face controls). The exact bundle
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
| MMD Tools (GPL-3.0) | reading a PMX/PMD character; installed as a Blender add-on | vendored in `third_party/character_import/mmd_tools` |
| OpenCC (Apache-2.0) | name conversion inside MMD Tools | vendored in `third_party/character_import/opencc` |
| Blender 4.5+ | run time | your own Blender install; portable `.blend` bundles and character import |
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
| SMIRK `smirk_em1` checkpoint | the SMIRK project release (FLAME access required) | optional face-expression backend |
| FLAME 2020 `generic_model.pkl` | registration at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) | SMIRK's FLAME linear model |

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

### Optional face backend: SMIRK and FLAME

`face_track --backend smirk|auto` drives the 24 face channels from
[SMIRK](https://github.com/georgeretsi/smirk) (CVPR 2024) instead of MediaPipe's
478-point mesh. MediaPipe stays the default and the per-frame fallback, so the
engine runs without any of the assets below. Two files are needed, and **neither
is bundled or installed**:

- **FLAME 2020 linear model** — create a free account at
  [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de), log in, accept the licence
  shown there, and download the FLAME model archive (`FLAME2020.zip`); it contains
  `generic_model.pkl`. Place it at `models/face/smirk/FLAME2020/generic_model.pkl`.
  The licence you accept at registration governs your use: the FLAME 2023 open
  model is released under CC-BY-4.0 (commercial use allowed), while the earlier
  FLAME2020 release keeps the original research terms — confirm which you hold
  before commercial use. The SMPL/FLAME family is never redistributable from this
  repository.
- **SMIRK `smirk_em1` checkpoint** — download `SMIRK_em1.pt` from the SMIRK
  project's release (through the Hugging Face mirror, as project policy requires:
  `HF_ENDPOINT=https://hf-mirror.com`), to `models/face/smirk/SMIRK_em1.pt`. The
  checkpoint is trained on FLAME and its terms follow the FLAME access you hold.
  The SMIRK code itself is MIT.

Convert them into one graph with the offline script (torch is needed only here,
never at run time; the graph bakes FLAME, the eyelid directions and the
MediaPipe-topology embedding in as constants):

```sh
python native_engine/tools/smirk_export.py \
    --smirk-src <SMIRK checkout> \
    --checkpoint models/face/smirk/SMIRK_em1.pt \
    --flame models/face/smirk/FLAME2020/generic_model.pkl \
    --out models/face/smirk/smirk.onnx
```

It writes `smirk.onnx` (the graph `face_track` loads) and `smirk.onnx.lmk.json`
(the 109-point index sidecar) beside each other, and prints a landmark-parity
check against `FLAME.forward` before exporting. Creating the reference checkout
is a `git clone https://github.com/georgeretsi/smirk` plus a CPU `torch`, `timm`,
`onnx` and `onnxruntime` environment; loading `generic_model.pkl` goes through
`chumpy`, whose 0.70 release fails to import on numpy≥1.24 — either pin numpy
below 1.24 or patch `chumpy/__init__.py` to import `bool/int/float/…` from
`builtins` and `nan/inf` from numpy.

**Why these cannot ship.** `smirk.onnx` is not a thin wrapper: it carries FLAME's
shape/pose bases and joint regressor as constant tensors, so distributing it
redistributes FLAME-derived data and inherits FLAME's terms, not the MIT grant
here. That is the same reason the converted body-model store is not bundled (see
[Models are not shipped](#models-are-not-shipped)). Do not commit `smirk.onnx`,
`FLAME2020/` or the checkpoint; `models/` is git-ignored and absent from the
installed layout (`MOCAP_MODEL_DIRS` links only `graphs body_models reid yolo`).

### Optional face backend: GNM Head

`face_track --backend gnm` (and the sidebar's backend selector, project option
`face_backend: "gnm"`) drives the face from Google's
[GNM Head v4](https://github.com/google/GNM) (Apache-2.0): GLR 729-point
landmarks (the default `large` model, the reference preset's `vit_large`;
`--gnm-glr small` is the lightweight one), GMR mesh regression (the
camera-conditioned graph, fitter intrinsics focal = max(width, height)), the
reference PnP pose initializer, a C++ port of the official fitter
(`--gnm-fit` per-frame refinement, `--gnm-calibration` keyframe calibration,
`--gnm-temporal` chunked temporal fitting with the reference loss weights,
optimizer and temporal-term scaling, plus the sticky-lips, eyeball and
convex-hull anatomical terms), the OpenXR mapper, the post-processors and the
ARKit-52 / 24-channel exports.

The defaults follow the reference video preset: no per-frame refinement stage
(`face_gnm_fit` 0), 2000 keyframe calibration steps and 2000 temporal steps per
chunk (`face_gnm_calibration`, `face_gnm_temporal`; the sidebar shows both).
The stage writes `face_arkit.json` (the 52 ARKit weights, with the blink weight
rebuilt from the post-trim eyelid closure) and `face_gnm.npz` (identity,
expression, rotations, translation, OpenXR and ARKit per frame); the viewer draws
the GNM head and drives a character's ARKit shape keys from that track, and the
portable Blender bundle carries the GNM head as a point cache (`gnm_head.pc2`),
the ARKit track with its mapping tables (`arkit_mapping.json` / `.csv`) and, for
a generated Rigify Human rig, face controls keyed from the same track
([docs/gnm-rigify-face-mapping.md](docs/gnm-rigify-face-mapping.md)).

The GNM weights are not bundled (`models/` is git-ignored); the converted ONNX
graphs, shape model, metadata, vertex groups and precomputed tables live under
`models/graphs/face/gnm/` and are listed in `GET /api/models`. See
[`docs/gnm-integration.md`](docs/gnm-integration.md) for
the model files, the TFLite → ONNX conversion, the fitting stages and the
validation results.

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
                      configuration, GNM face backend and Rigify mapping,
                      roadmap
build.cmd | build.sh  configure, build and install into dist/
check.cmd | check.sh  run the Python-parity checks (development)
native_engine/src/    the engine: server, services, pipeline stages, maths
                      (`platform.cpp` holds what differs between Windows and Linux)
native_engine/tools/  pipeline executables, probes, graph rewrites, parity checks
native_engine/proto/  module wrappers the model exporters import (torch
                      re-statements of the MHR body model, the SAM head pieces)
native_engine/export/ model conversion driver + a snapshot of the exporters,
                      copied with proto/ into the reference tree
web/                  static front end (HTML/CSS/JS, no build step)
data/                 engine data files the model conversion installs (not committed)
third_party/          Eigen, the Kimodo motion-correction solver, the FlowHMR /
                      OSNet reference sources, and the MMD Tools character
                      importer with the OpenCC it imports
sdk/                  downloaded third-party packages (ONNX Runtime)
_legacy_python/       the Python reference implementation, kept for validation
                      only — nothing here runs it
```

Notable pieces: `server.cpp` (HTTP, job chain, uploads, takes), `services.cpp`
(child-process clients, CUDA DLL search path), `project.cpp` (receipts, atomic
manifests, SHA-256), `correction.cpp` plus `correct.cpp` and
`motion_correction.cpp` (the banded Gauss-Newton solver), `mixamo.cpp` and
`export_bvh.cpp` (retarget and export), `smpl.cpp` (SMPL-H surface), `rig_map.cpp`
with `rig_import.py` (rig import and slot mapping), `pmx.cpp`, `mmd_map.cpp` and
`vmd_writer.cpp` (MMD model, bone names and motion), `face_params.cpp`,
`face_arkit.cpp` and `face_bones.cpp` (the face stage and its delivery),
`camera_refine.cpp` and `placement.cpp` (shared camera and floor).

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

Linux uses `./check.sh` (same suite, same overrides, `PYTHON` must have numpy);
it is what runs on the 4090, including the GPU checks.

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

A full run is 131 checks — 128 `check_*_cpp.py` plus 3 `check_*_import.py` — and
they fall into seven kinds:

- **numerical parity** with the reference implementation — video decode, detector,
  ReID, tracker, SAM tokens, the FlowHMR denoiser and decoder, the VGGT camera, the
  whole correction solver (13 scripts), retargeting, BVH/Biped export, FBX writing;
- **structural** where the stage itself is not reproducible — SAM (cosine over a
  token block) and HaMeR (orthonormality, masks, the merge) — because the GPU
  kernels and the two video decoders move the numbers by more than a tolerance;
- **character** — rig import and mapping, fingers, clavicles, soles, empty
  contacts, takes, presets and the assembly API, a zipped character folder unpacked
  and imported with its textures, and VMD against a PMX name table;
- **face** — the stage's channels, expression bones, the C1c values against a
  close-up, and the ARKit mapping held to what a reader would expect (weights
  clamp to 0..1, a one-sided blink stays one-sided, a gaze turns the eyes opposite
  ways);
- **route and job behaviour** through the server — upload, contacts, correction,
  export, VMD, hands, face, preview, log, takes, characters, project admin, the job
  queue;
- **the workspace in a headless browser** — layout, the eight languages, timeline
  editing, rig assembly, the viewport renderer, upload by drag and drop;
- **the engine's own costs** — the card-aware residency plan and its early refusal
  (`check_vram_cpp.py`), and media responses that stream in bounded chunks with an
  `ETag` and an aborted download (`check_stream_cpp.py`).
`check_workspace_cpp.py` drives the page in a headless browser (layout, languages,
timeline editing), `check_i18n_cpp.py` compares the eight dictionaries with the
English one, and `check_project_admin_cpp.py` covers the project routes the
workspace uses (detail, thumbnails, rename, takes, copy). The character round adds
`check_rig_pipeline_cpp.py` (import through Blender, map, retarget, take),
`check_character_presets_cpp.py`, `check_face_arkit_cpp.py` and
`check_vmd_export_cpp.py`; the last re-reads the morph keys it wrote. The pose
deliverables add `check_npz_export_cpp.py` and `check_npz_route_cpp.py`,
`check_vrma_cpp.py` and `check_vrma_route_cpp.py`, `check_glb_cpp.py`,
`check_character_glb_cpp.py`, `check_blend_camera_cpp.py` and
`check_fbx_camera_cpp.py`.

## What is not ported

The engine runs FlowHMR end to end and retargets a take onto an imported PMX,
FBX or VRM/GLB rig. It exports BVH, FBX, a Blender project, a preview video, an
MMD motion
(VMD, with the camera and the expression track), a neutral pose archive (NPZ), a
VRM Animation (VRMA) and a skinned glTF of the character (`POST /api/characters/<name>/glb`,
with its materials and base-colour textures embedded). The workspace keeps the
original controls for everything the native engine cannot serve in place,
disabled, with a translated note:

- Other AI models (ExMR, GVHMR, MAMMA, PromptHMR, PEAR) and their add-ons
  (HTD Refine, FootMR, HandFlow), plus the 2D-analysis stage that belongs to GVHMR.
- Fast SAM, batching and hand-crop switches: the C++ FlowHMR service is one fused,
  batched, GPU-crop implementation, so the options are recorded and reported but do
  not change a run.
- The VMD output and the face morph keys are accepted through Blender with the
  vendored `mmd_tools` (facing and ±Z handedness asserted by
  `check_vmd_mmd_cpp.py`), not by MMD itself, which this machine does not run.
  Built-in preset cards — the upstream's cards that bundle a character mesh —
  are out of scope: a card here carries a path and a skeleton picture, never
  the mesh.
- Runs are queued one at a time, because two chains would need two sets of GPU
  services at once.

## Roadmap

Two rounds have landed since the first release. **VRAM residency and streaming
media** (2026-11-18): the FlowHMR stage reads the card's budget, picks the SAM
graph set and decides whether SAM loads beside the camera solve or after it,
refuses before loading anything when even one service does not fit, and reports
each stage's peak in the job log and in `GET /api/jobs`; clips, previews and
exports are served from disk in bounded chunks with an `ETag`. **The camera,
character and face round** (2026-12-01): FlowHMR re-synced to the upstream state of
2026-11-28 (intrinsics, background refine, export floor), the camera travels with
the animation through the FBX, the VMD and the Blender project, a PMX or FBX rig
is imported through Blender, mapped slot by slot, saved as a preset card and
retargeted into a take that plays in the viewport, the VMD writer carries the
camera and the face morph keys, and the face stage gates its 24 channels against a
real close-up. **The deliverables round** (2026-12-02..05): the shot framed around
the actor with the shared camera and floor, the pose deliverables beyond
BVH/FBX/VMD — a skinned glTF of the character, VRM Animation and neutral-pose
archives, face rigs, the character's planted feet locked after the retarget — the
face head delivered with the main blend export, characters assembled from
VRM/GLB beside PMX/FBX, a non-T rest levelled to a true T-pose before anything
binds it, and the retarget's mirror, rest-yaw and slot-map fixes the VRM rigs
exposed. **The shared library round** (2026-12-05..07): the characters moved into
one library every project reads and writes — adopted from per-project folders by
a start-up migration, replaced on a confirmed re-import with the operator's map
kept, retired together with every project's take — beside a texture-display
toggle in the viewport, repacked-archive names and textures that survive the
unpack, and the take-build races that a page and a poll could start removed.

What remains — per-layer SAM paging for cards under 5.3 GiB, a worker pool for
stalled downloads, and the
measurements the earlier decisions rest on — is in [docs/roadmap.md](docs/roadmap.md)
and [docs/round2-flowhmr-retarget-face.md](docs/round2-flowhmr-retarget-face.md).

## License

Original RGB MoCap code and documentation use the [MIT License](LICENSE).
Third-party components and model files retain their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Configuration

Everything an installation needs to know lives in `<install>/.env`: bind
address and port, whether it may leave loopback, where Blender and ffmpeg
are, and which Hugging Face mirror model downloads use. The template with every
key documented is `packaging/.env.example`; the install writes it to `dist/.env`
once and never overwrites it again. See `docs/configuration.md` for the keys and
for the LAN and reverse-proxy recipes.
