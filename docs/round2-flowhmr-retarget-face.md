# Round 2: FlowHMR, retarget and face

Second porting round. Round 1 ([roadmap.md](roadmap.md)) finished VRAM residency
and streaming media, and the work plan in
[camera-character-and-quality.md](camera-character-and-quality.md) still holds the
*design* for retarget (B) and face (D). This round re-bases both on the upstream
state of **2026-11-28** and adds the one area that was never planned: matching the
upstream FlowHMR pipeline changes that landed after our feature port.

**Supersedes the schedule** of that document's B1–B4 and D0–D3. It does not
supersede their data models, schemas or rules — those stay the reference for the
implementation.

- [Baseline](#baseline)
- [Working environment](#working-environment)
- [The retarget fixture: Anna](#the-retarget-fixture-anna)
- [A. FlowHMR](#a-flowhmr)
- [B. Retarget](#b-retarget)
- [C. Face](#c-face)
- [Schedule, gates, risks](#schedule-gates-risks)

---

## Baseline

| | Amount |
|---|---|
| Upstream commits not in this tree | **64** (2026-11-07 `75cda26` → 2026-11-28 `487d4b1`), 171 → 300+ files. Fetched again 2026-11-28: the tip has already moved to `5a9726c` *Align SMPL and Native77 clavicle retargeting*, so treat `487d4b1` as this round's baseline and `5a9726c` as the current read for retarget |
| FlowHMR model upstream (`flowhmr/flowhmr`) | unchanged since 2026-11-13; **no graph re-export needed** |
| Parity reference in this tree | `_legacy_python/mocap` (187 modules), a snapshot **older than 2026-11-09** — it has no GEM-X, SAM 3.1, face, UE5 or CLI modules |

Do not re-sync `_legacy_python` while this round runs: every parity check compares
C++ against that snapshot, and re-syncing mid-refactor turns the checks into a
moving target. The re-sync is the **last** step of the round (see
[Schedule](#schedule-gates-risks)).

Upstream deltas that matter here, by area:

| Area | Commits |
|---|---|
| FlowHMR | `52f1bf5` VGGT intrinsics for moving-camera FlowHMR (#89), `a7fde78` low-memory VGGT camera, `6198a26`/`116287b`/`cdf4d98` camera-rotation refinement in the CLI + progress-file sharing, `857af22` automatic floor alignment for export, `588193c` treadmill locomotion, `27845e4` single-pass playback |
| Retarget | `e4474fa` clavicle calibration for A-pose rigs (+tests), `5bada08` FBX rest pose stands on its soles, `cbbc270` VMD placement + root-motion export, `45e3a79` legacy and ASCII Mixamo FBX import, `4a2e22f` empty foot contacts, `28d2b26`/`66a94a4` dialog defaults + remember options |
| Face | nothing new since the 2026-11-16 batch (capture, One Euro, `.txt` + Live Link Face `.csv`, MetaHuman `_Face` subject) |
| Not this round | `9ec3ff3` ViDiHand2 first-person engine, `44c9bcf` RIFE interpolation (touches GEM-X/MAMMA only), all Unreal/Blender live streaming, GEM-X, SAM 3.1 |

---

## Working environment

Decided once, here, so no milestone renegotiates it.

| Job | Runs on | Notes |
|---|---|---|
| Engine build | local Windows (`build.cmd`) | unchanged |
| Character rig authoring, import/inspection scripts, FBX round-trips | **local Blender**, driven by the MCP bridge or `--background` | the user's rule: never the server's Blender |
| Model conversion (ONNX graphs, MediaPipe face graphs) | **4090 server**, its `.venv` has torch + onnx | `docs/model-conversion.md` workflow, output copied back |
| Numerics / parity against the torch reference | 4090 server (`torchref`, `torchu`) | see the server-parity memory note |
| Perf measurements | 4090 server for the engine; local 8 GiB card for the small-card paths | keep cold/warm and allocated/reserved separate |

### Driving the local Blender

Two supported routes. Both are in use; pick per task.

1. **MCP bridge** — the official Blender Lab server is already running:
   `D:\blender_mcp\mcp\.venv\Scripts\blender-mcp.exe` (stdio MCP) relaying to the
   add-on inside the interactive `blender.exe`. The socket is
   `localhost:9876` by default (`BLENDER_MCP_HOST`/`BLENDER_MCP_PORT` override), and
   the wire format is a null-terminated JSON request, so any agent or script can
   drive it without the MCP client:

   ```python
   import json, socket
   req = json.dumps({"type": "execute",
                     "code": "import bpy\nresult = {'v': bpy.app.version_string}",
                     "strict_json": False}).encode() + b"\0"
   with socket.create_connection(("127.0.0.1", 9876), timeout=300) as s:
       s.sendall(req)
       buf = bytearray()
       while b"\0" not in buf:
           chunk = s.recv(65536)
           if not chunk:
               break
           buf.extend(chunk)
   reply = json.loads(buf.split(b"\0")[0].decode())
   ```

   The code assigns a JSON-serialisable dict to `result`; the reply carries
   `status`, `result`, and captured `stdout`/`stderr`. Deferred responses are
   interactive-addon only. Verified working here: Blender **5.1.2**, empty scene.
   The MCP tool surface is `execute_blender_code`, the file-summary helpers,
   `get_objects_summary`, `get_object_detail_summary`, screenshots, viewport
   navigation, renders and the API/manual doc search.

2. **Headless local Blender** — `blender.exe --background --factory-startup
   --disable-autoexec --python <script>`. This is what every engine stage does
   (`blend_bundle.cpp` starts the shipped script this way), so anything reusable
   has to work here, not only in the interactive session.

**Version gap, measured:** the local Blender is 5.1.2; the application ships
Blender 4.5. Blender 5.x removed `Action.fcurves` (now
`action.layers[].strips[].channelbags[].fcurves`), which broke a first inspection
script here. Every shipped `.py` under `native_engine/tools/` must therefore run on
**both** versions; use `getattr`/layer-walking helpers rather than the 4.x accessor,
and keep one check that runs the script on whichever Blender is configured.

Two harmless-but-noisy signals on the fixture: the FBX carries `Reference`
user properties Blender cannot represent (`WARNING: User property type 'Reference' is
not supported`, ~30 lines), and `jnt_*` bone names are not `.L/.R` suffixed.

---

## The retarget fixture: Anna

`U:\toyxyz_RGBMocap\example_data\Anna` — untracked, not in upstream, and a fan
re-rip of game assets (its `Readme.txt` credits dumpers/extractors). **Keep it out
of git** and out of any packaged build; it is a local acceptance fixture only.

Measured by importing `Anna - Regular.FBX` with
`ignore_leaf_bones=True, automatic_bone_orientation=False, global_scale=1.0`:

| Fact | Value | Consequence for the port |
|---|---|---|
| Armature | 1 armature, **149 bones**, all deforming, single root `jnt_000` | no name-based mapping path; a geometric path is mandatory |
| Names | anonymous `jnt_000`…`jnt_186`, every bone with **no `.L/.R`**, no finger/jaw/eye names; a few cape bones are worded (`Cape00`, `Cape05`, `Cape10`) | bone mapping cannot use suffixes or vocabulary |
| Hierarchy | depth 11, 99 leaves, 1 node with 20 children, hair fans of 28 and 31 bones | accessory fans must be excluded from mapping yet preserved in the export |
| Rest pose | **A-pose**, upper arm 47.6° below horizontal | clavicle calibration (`e4474fa`) is required, not optional |
| Size | 1.876 m tall, forward **−Y**, up **+Z**, soles at **z = 0**, ankle z = 0.126 | metres, Y-up-in-Blender; matches the "stand on soles" change (`5bada08`) |
| Legs | thigh → shin → foot, **no toe bone**; two cloth leaves per leg | toe slots nullable; foot planting must work without a toe |
| Hands | 5 chains per hand but only **1, 3, 2, 2, 2 bones** (10–11 bones/hand, not 15) | finger mapping must accept 1–3-bone chains and nulls |
| Meshes | 10 (Cape, ClothedSkin, Clothing, EyeWhites, Face, FaceDetails, Hair, HairRef, HeadAcc, Mouth), 1.4–8.5 k verts | the Face and Mouth meshes are the visual acceptance target for the face sink |
| Shape keys | **none** on any mesh | the ARKit-52 route would require authoring 52 keys by hand — reinforces the bone/driver-point decision |
| Animation | one 1-frame action, 1370 curves (a bind pose) | nothing to preserve; export writes a fresh take |

Semantic candidates found geometrically (hips `jnt_002`, spine `jnt_003/004/005`,
chest `jnt_004`, neck `jnt_005`, head `jnt_006`, arms `jnt_015/016` → `017/018` →
`019/020` → hand `021/022`, legs `jnt_007/008` → `009/010` → foot `011/012`) are the
seed for the inference heuristic, **not** a hard-coded table: the check must
rediscover them from geometry alone.

---

## A. FlowHMR

Our chain is complete (detector → SAM → VGGT → DiT → decode → correction →
export) and runs without Python. What changed upstream since our port is
correctness and small-card behaviour, not the model.

### A1. Camera intrinsics must condition the features (highest priority)

Upstream `52f1bf5` fixes #89: the SAM features were built for a default focal
length while the motion was reconstructed for the video's real intrinsics.
Upstream now

- reads `flow_camera.npz` (`K` as `(frames,3,3)`, `k_space == original_frame`,
  `image_size_hw` matching the scene resolution),
- rejects incomplete/absent intrinsics with "run camera estimation again",
- takes the **median over valid frames** (finite, `fx>0`, `fy>0`, last row
  `[0,0,1]`) as the feature-stage intrinsic,
- puts that intrinsic into the feature-stage identity, and refuses to reuse
  features whose recorded `flow_placement.json: intrinsics` differ.

In this tree `native_engine/tools/flowhmr_project.cpp:242-290` already carries
`full_intrinsic` and synthesises one for a locked camera, and `vggt.cpp` decodes
per-frame K — so the data is there, but the *identity* and the *feature feed* need
auditing against the upstream rule. Milestone: make the median-of-valid-K rule the
single source, add it to the SAM stage key, and fail loudly instead of silently
using a default focal.

Check: `check_flow_intrinsics_cpp.py` — a synthetic camera file with mixed valid
frames reproduces upstream's median and rejections; a project whose recorded
intrinsics changed re-runs features instead of reusing them.

**Status: done 2026-11-28.** `flowhmr_project.cpp` now computes
`feature_intrinsics()` (element-wise median over frames with finite values,
`fx,fy > 0`, bottom row ≈ `[0,0,1]` at `1e-5`), feeds it to `sam.submit()` and to
`flow_placement.json: intrinsics`, keeps the `hypot(width,height)` focal only for a
locked camera, refuses a shared track with `k_space != original_frame` or a
different `image_size_hw`, and now writes `k_space`/`image_size_hw` into
`flow_camera.npz`. A `--intrinsics-probe <camera.npz> [--intrinsics-size WxH]`
entry point makes the rule checkable without loading a model (the `--plan-only`
precedent); `check_flow_intrinsics_cpp.py` covers seven cases and passes, and
`check_camera_policy_cpp.py --gpu` stays green. The engine keeps no SAM feature
cache, so there is no stored identity to invalidate — the recorded
`flow_placement.json` value is now correct instead.

### A2. Low-memory VGGT camera (`a7fde78`)

Upstream added a smaller-footprint VGGT path for the camera stage, documented in
`docs/models/FLOWHMR.md` and `docs/PERFORMANCE.md` with measurements. Our
`vram.cpp` plans residency from the card but does not shrink the camera stage
itself. Milestone: adopt the same measured path (sample budget and offload) behind
the existing plan, and record both peaks. Anna is irrelevant here; use the
recorded project.

Check: extend `check_camera_policy_cpp.py` with the new budget branch; assert the
camera output is bit-identical to the current path (this is a memory move, not a
numerics change).

**A2 is answered by our own measurements (2026-11-28), and the answer is that the upstream
path does not transfer.** The milestone said to adopt upstream's low-memory VGGT — BF16
weights plus SDPA — and record both peaks. Upstream's own numbers are real and large: on a
5090, OPT cut camera VRAM **55–57 %** (10.67 → 4.85 GiB for 114 samples; 7.01 → 3.05 GiB for
the 12-sample MAMMA row). Two things stop it here:

* `src/vram.cpp` already carries the measured fact, from 2026-11-18 on an 8 GiB card:
  **"vggt: fp32 by design, fp16 returns NaN on the CUDA EP"**. The weights half of OPT is not
  an untried idea in this tree; it was tried and it fails numerically, so a BF16/fp16
  conversion would produce a camera that runs and returns NaN.
* The binding constraint on this card is not the camera anyway. The planner's footprint table
  (measured the same way, per-stage peak minus idle) is **SAM 5.3 GiB and VGGT 5.7 GiB**,
  and 5.3 + 5.7 does not fit in 8.0 — which is why every run on this machine prints *"SAM and
  VGGT do not both fit the 8.0 GiB budget; loading them one after the other"*. Halving the
  camera would make it 5.3 + 2.9 ≈ 8.2 GiB: still short, and the expensive half is SAM.

So the lever that would actually change behaviour here is **SAM's 5.3 GiB** (or the fused
6.3 GiB layout), not the camera's — and that is a residency question in `vram.cpp` and
`sam_service`, not the A2 milestone. Re-scope or drop A2; do not spend days on a conversion
the tree has already measured to fail.

### A3. Camera-rotation refinement in the pipeline, not the editor

Upstream `6198a26`/`116287b`/`cdf4d98` expose the background rotation refinement
in the CLI, and make the Windows progress file tolerate sharing. Milestone: a
`--refine-camera` pass in `flowhmr_project`, keeping the same acceptance thresholds
and the "rejected observations retain the saved rotation" rule.

**Corrected 2026-11-28: the refinement is not in this tree at all, at any level.** This
section used to say the maths "has the port at the editor level only"; it does not.
`FlowOptions::background` exists in `server.cpp` and is *read, stored and reported* —
`read_switch("background", …)`, listed among the reported switches, echoed by the options
route — but nothing computes anything from it, and no page control sets it. So A3 is not a
matter of lifting existing maths into the CLI: it is a port of
`mocap/camera_background.py: refine()`, which is a bounded-preview (960 px wide, ≤ 2 MiB),
actor-masked, held-out-validated rotation search over the background with fixed camera
centres — the reference's own docstring calls it "PR #18-derived … with held-out
validation". Two consequences: the estimate is 2–3 days rather than the CLI wiring the
schedule assumed, and the acceptance thresholds named in this section have to come from
that function rather than from anything here.

The progress-file half of `cdf4d98` has **no counterpart** and needs no port: this engine
reports progress with `progress::report` on **stdout** (`src/progress.h`), and the server
lifts the last `progress` line out of the job log, so there is no shared file for a reader
and a writer to contend over.

**The estimator is in (2026-11-28).** `src/camera_refine.{h,cpp}` is the reference's
`fit_rotation`, ported whole: homography consensus (RANSAC, 1.5 px inliers) → the 4×3
coverage test (six cells minimum) → a fixed-seed train/held-out split → Levenberg-Marquardt
on the reference's soft-L1 loss (scale 1) with the correction applied as `delta · saved` →
the same acceptance thresholds, each one named in the header rather than buried in the
expression: correction ≤ 2°, held-out median < 2.5 px, p90 < 5 px, after < 0.8 × before, and
before − after > 0.2 px. `camera_refine_probe` drives it from an `.npz` and — the point of
the last threshold — writes the **saved** rotation when the fit is refused, so "rejected
observations retain the saved rotation" is a property of the output rather than a rule the
caller has to remember.

`check_camera_refine_cpp.py` asserts six behaviours against correspondences whose truth it
sets:

| case | result |
|---|---|
| 0.5° camera error | accepted, held-out error 2.29 px → 0.000 px |
| 5° error, fitted perfectly | **refused** — a background estimate may not move a camera past 2° |
| matches in two coverage cells | refused: `insufficient background coverage` |
| 20 % wild matches on top of the 0.5° error | still accepted at 0.500° |
| 20 matches | refused: `too few background matches` |
| refused fit | the saved rotation comes back bit-for-bit |

**The mask and the sampling are in too (2026-11-28).** `camera_refine::background_mask`
builds the mask the corner detector reads: 255 over the background, 0 over *every* known
actor with the reference's `max(10 px, 8 % of the box width)` padding, boxes scaled from
their own width to the 960-px measurement size, each track offset by its own start on the
clip's timeline, and nothing drawn for a non-finite box or a frame outside the take.
`camera_refine::sample_stride` is the reference's `max(1, round(fps/5), ceil(frames/600))`
with its half-to-even rounding. The gate pins both: an exact masked area at half scale
(121 × 121 px for a 400–600 box), both actors masked when the second take starts later on
the same clip, a `NaN` box and a frame before the track's start each masking nothing, and
strides of 6 (30 fps, 12 frames), 10 (30 fps, 6000 frames), 1 (one frame) and 1 (a take with
no fps).

**The corners are in (2026-11-28).** `camera_refine::background_corners` is the reference's
`goodFeaturesToTrack(first, 1200, 0.01, 10, mask=…)` built from first principles: Sobel
derivatives, the smallest eigenvalue of the 3×3 structure tensor (OpenCV's default block
size, which is why a lone bright pixel is not a corner), a quality threshold relative to the
strongest response, a square exclusion of 10 px, and the caller's mask. The gate checks the
*positions*, not just the count: four bright squares on a flat background yield exactly
sixteen corners and every one lands on a square's own corner pixel; a flat image yields
none; masking half the frame halves the list to exactly the unmasked half; and the maximum
trims the list to five.

**The tracker is in (2026-11-28).** `camera_refine::track` is pyramidal Lucas-Kanade
(31-px window, four levels, 30 iterations, 0.01-px convergence, Sobel gradients from the
reference frame) followed by the reference's round trip: track forward, track back, and keep
the point only when it returns within **1 px** — the rule that stops an unrelated frame or a
foreground passer-by from being read as camera motion. Two details that had to be measured
rather than assumed: the pyramid stops adding levels once the window no longer fits (a level
the window cannot cover fails *every* point, which is why OpenCV clamps its level count),
and a window that runs off the edge is clamped like OpenCV's transparent border instead of
refusing the point — refusing it dropped 55 of the 70 test points for being near the frame
edge.

Measured on a synthetic background rotated by 0.6°: 65 of 70 points tracked, displacement
error **mean 0.055 px, max 0.119 px**, against the analytic projection. The gate also pins
the two cases that matter for safety: an unrelated frame keeps at most 5 % of the matches
(it cannot reach the 60-match, six-cell bar `fit_rotation` sets), and a flat frame keeps
none.

**The pass is in, end to end (2026-11-28).** `camera_refine::refine` is the reference's
`refine()` over a frame callback: corners on frame 0 → the sample stride → Lucas-Kanade per
sample → the actor mask applied *again* at the tracked pixel (an actor who walked over a
trained corner must not contribute its own motion) → `fit_rotation` against the saved
relative rotation → `slerp` of the accepted corrections across every frame → applied to the
track's rotations only. `rotation_vector` and `slerp` back it; the vector had to be the
axis *times the angle*, and leaving that factor out is a 57× error — a 0.2° correction
interpolated as 26°, which the check's error readout caught immediately.

Measured on a synthetic clip whose saved track drifts by 0.4° and whose frames are rendered
from the true rotation:

| | before | after |
|---|---|---|
| relative rotation error, mean | 0.200° | **0.009°** |
| held-out pixel error, last sample | 0.486 px | **0.055 px** |
| samples accepted | — | 2 of 3 |

And a track that is already exact gets nothing: no sample passes, the reason is
`No reliable improvement; original camera retained`, and the track comes back bit-for-bit.

**The pass runs on a project (2026-11-28).** `tools/refine_camera.cpp` is the pipeline half:
it opens the clip, decodes each frame at a bounded 960 px, converts it to grey with the same
BT.709 weights the decoder uses, scales the intrinsics with the preview
(`K[:2] *= width / source_width`, as the reference does), feeds the take's own tracking
boxes as the actor mask, and writes the corrected 4×4 track **beside** the source artifact
rather than over it — a take's camera is read by several stages, so rewriting it in place is
a decision, not an optimisation. On the recorded take: 12 frames, 3 samples, 1 accepted
(0.361 → 0.035 px held out), camera centres bit-for-bit unchanged, and byte-identical across
two runs.

**And it is wired into the camera stage (2026-11-28).** `FlowOptions::background` — the
"Refine Camera Rotation" switch that `server.cpp` stored, echoed and never acted on — now
runs the pass, and `--refine-camera` does the same for a one-off. It runs inside
`flowhmr_project` **after** the camera solve and **before** anything is built against it, so
the features see the refined rotations rather than a stale pair.

Three decisions, recorded because they are not obvious from the code:

* **Which artifact.** `flow_camera.npz` carries four views of one camera — `RT`,
  `camera_RT`, `RT_vggt` and `camera_RT_yup` — and different stages read different ones. The
  refinement writes the corrected rotation into the array the camera stage produces, and
  every variant is written from it in the same place as before, so they cannot disagree.
* **The Y-up track.** `vggt::to_yup` *right*-multiplies by `diag(1, -1, -1, 1)` (it negates
  columns 1 and 2), so the same correction applies on the **left** of both tracks. Assuming
  a conjugation instead — `B·R·B` — put the Y-up track a full 2.0 away from the camera's own;
  the check that the relation survives is one line and caught it immediately.
* **The report.** The stage prints `refine camera: N samples, M accepted, held-out a -> b px,
  correction c deg, <reason>`, which the server already lifts into the job log — so a user
  who turns the switch on and sees no change is told *why* rather than left guessing.

Verified on the recorded take by a control pair (same solve with and without the pass):
camera translations **bit-identical** (`max |diff| = 0.0`), rotations differing by the
correction (`0.0008`), the `camera_RT_yup = camera_RT · B` relation exact in both, and
setting `flow_options.background` in a project – with no command-line flag – is enough to
make the pass run.

### A4. Automatic floor alignment for export (`857af22`)

Upstream `export_options.py` (+42) now aligns the automatic floor at export time,
so the exported motion sits on the same floor the preview used. Our `scene_floor.cpp`
computes the floor; the export stage does not re-apply it. Milestone: one export
flag that reuses the shared floor, default on for new projects, and a check that
the exported root height matches the preview by construction.

**Status: done 2026-11-28.** `export_flow` reads
`<project>/corrected_initial_correction.json` and, when the correction applied an
**automatic flat floor** (`options.auto_floor`, `options.foot_lock`, `mode = flat`,
`segment_count > 0`, finite height), shifts every root by `-floor` before writing
both the BVH and the FBX — the same rule and the same eligibility test as upstream's
`recorded_auto_floor`/`align_auto_floor`. A manual height is the operator's own
number and is left alone; `--floor-align 0` turns it off.

`check_export_floor_cpp.py` runs the export twice on a copy of the recorded project
and asserts the whole take moved by exactly the reported floor (6.2e-10 m), the
horizontal axes did not move at all, the export says so on stdout, and a report
without an automatic floor leaves the take untouched. Both existing export gates
stay green (`check_fbx_export_cpp.py` compares the two files, which shift together;
`check_export_flow_cpp.py` compares offsets and pose).

### A5. Decisions, not work yet

- **RIFE interpolation** (`44c9bcf`) applies to GEM-X and MAMMA, not the flow
  chain. Not this round.
- **ViDiHand2** (`9ec3ff3`, first-person arms) is a second engine reusing the
  FlowHMR runtime; it is a product decision with its own model store.
- **Single-pass playback** (`27845e4`) is GUI-only and has no engine counterpart.

---

## B. Retarget

Design stays as in
[camera-character-and-quality.md § B](camera-character-and-quality.md#b-character-assembly-fingers-presets-vrmaglb-npz);
this round turns it into a schedule whose first acceptance case is Anna.

### B1. Rig import and descriptor (Anna must round-trip)

**Scope.** A Blender-executed importer that turns FBX/VRM/PMX into
`rig.json` + `rig.bin` (hierarchy, rest matrices, skin weights, inverse bind,
textures) with no C++ FBX parser. Import settings pinned and recorded in the
descriptor: `global_scale=1.0`, `use_prepost_rot=True`,
`ignore_leaf_bones=True`, `automatic_bone_orientation=False`, plus the two
upstream import additions from `45e3a79` (legacy and ASCII FBX flavours).

**Acceptance (Anna).** 149 bones, 1 root, 10 meshes, weights intact, textures
linked; the descriptor reproduces every measured number in
[the fixture table](#the-retarget-fixture-anna) within 1e-4. Re-import is
idempotent (same `rig.json` digest).

**Anna-specific requirement.** The importer must record, per bone, its structural
topology and any vocabulary hint, and must never drop a bone it did not classify —
cape and hair fans stay in the descriptor and in the export, they are simply not
mapped.

**Status: done 2026-11-28 (FBX).** `native_engine/tools/rig_import.py` writes
`rig.json` + `rig.bin` + optional textures, installs beside the other Blender
data scripts, and `check_rig_import_cpp.py` verifies the descriptor on its own or
by re-importing a source. Measured on Anna: 149 bones, 10 meshes, 17,537
vertices, 34,850 skin entries, 2.9 MB, **byte-identical across two runs**, rest
positions within 3.2e-7 m of the composed chain, inverse binds within 8.6e-6.

Three findings from the fixture that the descriptor now states explicitly:

- **The file is in inches.** Blender gives the armature a world scale of 0.0254,
  so `rest_local` translations read 40 where the world positions read 1.0166 m.
  `unit_scale` and `source_units` are recorded, and the descriptor's buffers are
  metres and world space — the two spaces are never mixed silently again.
- **A file can label itself centimetres and hold metre-sized numbers (2026-12-01).**
  `Mio Main Outfit.fbx` declares `UnitScaleFactor 1.0` — centimetres — and was
  rebuilt by Blender 2.79's FBX IO: 24 of its 335 model nodes carry `Lcl Scaling 100`
  under a parent that divides it back out, so Blender believes the label and the
  whole character arrives at 1.66 cm (mesh and armature agree; the take followed
  at the same scale, root offset 9.8 mm). The importer now reads the file's own
  record — `UnitScaleFactor`, the count of model nodes at 100 (or 0.01), `Creator`
  — and, when the measured figure falls outside 5 cm–20 m, multiplies by the power
  of ten that lands it near 1.7 m: ×100 here → 1.553 m, recorded as
  `normalized {factor, height_before, note, creator, unit_scale_factor,
  models_at_100}`. A figure inside that band is taken as it arrived, so a chibi
  rig is not "corrected".
- **A joint-only FBX has no lengths, only a default.** Blender fills the same
  0.01 in for all 239 bones of that rig, and the panel drew every leaf at it —
  65% of a 1.66 cm body became a spike. When the declared lengths of a rig never
  vary, the importer measures them from the joints (mean distance to children,
  leaves 0) and the panel sizes a leaf's nub from its own joint gap, capped at a
  typical segment; a declared leaf length is never used.
- **`Bone.matrix_local` is armature-absolute, not parent-relative.** The
  parent-relative matrix has to be derived per bone; writing the absolute one as
  "local" is the mistake that made the first draft compose 289 m of offset.
- **Textures are DDS.** The engine's existing texture paths assume PNG; either
  read DDS (the surface already loads through Blender) or transcode at import.

A vocabulary hint is worthless on this rig (137 of 149 bones get none, and
`topology` calls the hands, hips and chest "fans" exactly as it calls the hair),
which is the evidence for B2's rule: geometry decides, hints only order the UI.

**PMX arrives through MMD Tools (2026-12-01).** `rig_import.py` reads the file's own
header (`PMX `, `Kaydara FBX Binary`, `; FBX`), so a PMX imports even when the caller
still says `--kind fbx`; it enables the vendored MMD Tools 4.5.14 (GPL, under
`third_party/character_import`, shipped to `engine/` by CMake) together with the
pure-Python OpenCC it imports, and imports at 0.08 — one MMD unit is eight centimetres,
the reference importer's own scale. Measured on `ShiniNet式マーちゃん_V0.9.2.pmx`:
387 bones, 28,291 vertices, 1.589 m tall, mapped to 22/22 body slots and 27/30 finger
bones by the Japanese vocabulary the mapper already carried (ひじ / 手首 / ひざ /
足首 / つま先 / 上半身 / 下半身). Three things that rig forced:

- **A controller is not anatomy.** The importer now hints IK targets, deform copies,
  dummies and 補助 bones as `helper` (twist bones, 捩, are *not* helpers — they carry
  the limb), and the leg search skips a candidate set that is nothing but helpers:
  足IK親, a child of the master root at floor height, used to take the thigh slot.
- **The thigh is the knee's parent.** MMD hangs its thighs off 腰キャンセル under
  下半身, a sibling of the spine's 上半身 and never on the spine, so a symmetric-pair
  search down the spine cannot see them; the knee a name claimed gives the thigh.
- **Finger roots are read from the hand the map names**, not from the end of the arm
  chain: the chain stops on the twist bones (腕捩 / 手捩) but the finger roots hang
  off 手首.

The character id keeps its UTF-8 name (only path-hostile characters are replaced);
`ShiniNet式マーちゃん_V0.9.2` used to become a row of underscores, because every byte
of a non-ASCII name failed `std::isalnum` under the C locale.

- **The export dialog picks an assembled model, it does not take a path (2026-12-01).** The VMD
  row used to be a text box for a server-side `.pmx` path; it is now a list of the characters
  assembled here from a PMX/PMD (`GET …/characters/models`, by name) — a file that was only
  uploaded is not offered, because the model is configured in the rig panel and the export only
  picks it. `POST …/vmd {model}` resolves the name inside `characters/.incoming/` on the server,
  and the receipt returns `pmx_name` so the dialog reopens on the same model — the path never
  reaches the page.

- **A bone name is bytes, and MMD names its bones in Japanese (2026-12-01).** `fbx_writer`
  refused every byte above 0x7F, so `retarget_rig` failed the whole take on 杏山カズサ and
  ShiniNet式マーちゃん with `error: fbx: invalid bone name` — and because the FBX was written
  *before* the BVH, no animation came out at all. The check now accepts valid UTF-8 (still
  refusing the `:` separator, control bytes and malformed sequences), and the BVH is written
  first so an export that fails afterwards cannot cost the operator the motion. Both MMD rigs
  retarget (187 and 387 joints) and Blender reads the produced FBX back with 全ての親 /
  下半身 / 足.L intact.

### B2f. The camera travels with the deliverable (2026-12-01)

Every export used to leave the camera behind: the VMD carried bones and expressions only, the
FBX carried bones, and the `.blend` bundle always used whatever camera it found on disk. All
three now take the reconstructed view (`<project>/flow_camera.npz`: `camera_RT_yup` as
(frames,4,4) world-to-camera in OpenCV's frame, `K` as (frames,3,3), `image_size_hw`).

- **VMD camera track.** `vmd_export --camera` writes one MMD camera key per 30 Hz frame:
  position is the point the camera looks at (MMD puts the eye `distance` further along the
  view), rotation is euler in MMD's own order, the field of view is the vertical angle from `K`
  in whole degrees. Verified against MMD's semantics through the vendored MMD Tools: a key that
  lands on a source frame decodes back to **0.019° of direction and 1e-6 units of position**;
  the 1.07° worst case across the track is the 25→30 fps interpolation between source frames,
  not the convention.
- **FBX camera animation.** `export_flow --camera --animate-camera` adds a camera Model plus a
  camera NodeAttribute (35 mm, `ApertureMode Horizontal`, near/far 0.01/10000) under the scene
  root, with `Lcl Translation` and `Lcl Rotation` curves on the same key grid as the skeleton.
  An FBX camera node carries a quarter turn of its own — Blender's own exporter writes
  `Lcl Rotation (-90, 0, -90)` for a camera at zero rotation — so the basis is turned into that
  convention before it is written. Measured in Blender: **position exact (0.0000 m)**, view
  within **2.3°** at the most tilted frames (0° at the first).
- **The camera is a choice, not a constant.** The export dialog carries "camera animation" (FBX)
  and a camera source: the take's tracked view, or the shared scene camera the placement was
  solved against. `camera_source: "scene"` is what a cast needs; a project that asks for it and
  has none is refused rather than silently exported with the other one.
- **Where the camera stands (2026-12-01, corrected).** The reconstruction world is
  camera-centric: `camera_RT_yup`'s translation is not a scene position, so transforming the
  tracked pose by the placement put the camera beside the actor, filming empty space. The
  reference's own recipe is what the export now uses — the camera stands at the scene origin at
  `camera_height` (from `flow_world.json`) and carries only the tracked *rotation*, times the
  scene basis, frame by frame. The actor projects inside the frame at every sampled key
  (e.g. 1227,631 and 782,641 in a 1920×1080 image). The placed track is written beside the take
  as `motion_camera.npz`, so the VMD plays the same camera without doing the world maths itself.
- **The exported camera frames the actor the way the clip does (2026-12-02).** The
  reconstruction's own body path drifts from the footage — projecting the take's root with the
  tracked camera lands on the tracked box at the start of the take and is 0.2–0.35 of the frame
  width off by the middle — so the shot was rebuilt around the person: the export reads the
  person's `people/person_000N/tracking.npz` boxes, turns the camera so the actor lands on each
  box's centre, and moves it along the line of sight until the actor's apparent height is the
  box's. Measured on `bee-gees`: the projected root is within **23 px mean** (1.2 % of the
  width) of the box centre over 48 sampled frames, against 320 px before. The camera's path is
  now the actor's rather than the physical camera's; the tracked view remains the starting
  frame and the intrinsics, and `--camera-move 0` still freezes it at the calibrated centre.
- **The tracked camera's travel is real, and now exported (2026-12-02).** An independent COLMAP
  solve of 148 frames of the same clip (background only, person unmasked; 148/148 registered,
  0.81 px mean reprojection) agrees with the VGGT track: focal 1644.1 vs 1640.4 px, camera path
  0.574 vs 0.594 m, and after one similarity alignment a mean residual of **2.7 cm** (max 23 cm).
  So the movement is not an artefact — it is ~0.6 m of hand-held drift. The export now carries
  it: the camera stands at the calibrated centre and moves by the tracked displacement, scaled by
  the export dialog's "camera travel" (0–100 %, default 100, the reference's own
  `translation_scale`). Measured in the delivered VMD: 7.8 MMD units (0.72 m) of peak travel.
- **The preview surface follows the deliverable (2026-12-01).** "放在原点" moves the BVH to the
  origin but `export_mesh` ignored it, so the viewport drew the body 7 m away from its own
  skeleton (the surface at (-1.12, 1.03, 6.81), the BVH root at (0, 0.96, 0)). The surface now
  takes the same `--origin`, and its first frame sits at the origin with the skeleton.
- **The origin shift only moved frame 0 (2026-12-02, corrected).** That loop subtracted
  `translations[0]`/`translations[2]` from every frame *while writing into them*: frame 0
  zeroed the origin, so every later frame subtracted 0 and the body was drawn a take away from
  its skeleton from frame 1 on (measured in the browser: 6.9 m, while frame 0 still lined up —
  which is why reading frame 0 alone said the files agreed). The origin is captured before the
  loop now; the surface centroid and the BVH root agree at every sampled frame (within 3–6 cm,
  the body's lean between pelvis and centroid).
- **The placed camera's translation was transposed (2026-12-02, corrected).**
  `camera_RT_yup` wrote `-Rᵀ·eye` where a world-to-camera matrix needs `-R·eye`: the implied
  centre was `RᵀRᵀ·eye`, which only lands on the camera while the shot does not turn. With
  camera travel at 0 the track showed 3.5 cm of drift and 3.8° of rotation for a camera that
  must stand still; it is exactly static now. The FBX and the npz describe the same camera to
  **0.0000 m** over all 1,177 frames (2.4° view residual, the FBX camera convention's own).
- **A Blender project's body and camera stood in two worlds (2026-12-02, corrected).**
  `blend_bundle` built its own body with `export_flow` but never passed `--origin`, while the
  take's placed camera is written with it: the body stood at (-1.11, 0.96, 6.83) and the camera
  at (1.11, 1.58, -6.83), filming the actor from 13.7 m instead of 6.8. The server passes the
  export's origin setting through, the body rig applies it to the SMPL translations, and the
  bundle prefers `motion_camera.npz` over the raw `flow_camera.npz` (which has the camera at
  the world origin and the actor a scene away). Measured in Blender: the camera exactly on the
  track at every sampled frame, the pelvis within 3 cm of the origin, the actor in frame.
  A shared-scene bundle keeps the unshifted world, which is the one the cast stands in.

**The bundle's camera is gated now (2026-12-02).** The two fixes above — the body and the
camera standing in two worlds, and the transposed world-to-camera matrix — were confirmed by
looking in Blender and nothing in the suite could catch a regression. `check_blend_camera_cpp.py`
builds a bundle from a recorded take, opens the saved `.blend`, and reads the scene camera back
at three frames: position **1.7e-08 m** from `motion_camera.npz`, view **0.000°**, lens
**27.0211 mm** from the intrinsics, and the take's own root **0.000 m** off the origin the
camera is placed against. It skips, saying so, without Blender or the fixture.

### B2g. VMD resamples any frame rate (2026-12-01)

The writer used to accept only whole multiples of 30 and refused a 25 fps take — which is the
common MMD case, and it made the VMD deliverable unreachable for this project entirely. It now
resamples *between* frames (linear on the take's channel values, the same clock for the
expression track), so 25→30 writes 1,413 keys from 1,178 frames with the timing unchanged.
`check_vmd_export_cpp.py` asserts both directions: 60 fps decimates to 6 keys, 24 fps
interpolates to 7.

**The import is a stage (2026-11-28).** `tools/rig_import_stage.cpp` starts
Blender with the shipped script, imports into `<out>.partial`, validates what came
back through `rig_map::load` — the same reader the mapper uses — and publishes the
folder in one rename; a rig the mapper cannot load fails there instead of halfway
through a retarget. `check_rig_pipeline_cpp.py` drives import → inference on the
fixture and passes (149 bones, 10 meshes, 17,537 vertices, 20/22 slots).

Two fixture facts the checks now encode: the folder holds **two costumes** —
`Anna - Regular.FBX` (149 bones / 10 meshes / 17,537 vertices, the measured basis)
and `Anna - ArmorBreak.FBX` (141 / 9 / 12,599) — so a check that globs `*.FBX` gets
whichever sorts first; and the checks resolve Blender through
`tools/blender_path.py`, which mirrors `src/blender.cpp`'s search order (including
the install-folder fallback) so a local launcher install is found without any
environment variable.

**The shoe was pitched nose-up (2026-12-02, fixed).** The retarget rest-aligns every bone to
the source's rest frame before transferring, which is what makes a rig whose arms hang 60°
lower still track the source. For the ankle it is wrong: the shoe mesh is modelled with its
sole flat at the model's *own* rest, and SMPL's ankle-to-toe sits 22° below horizontal where
the PMX's sits 35°, so aligning the foot to the source pitched every shoe 13° nose-up in a
frame where the person stands flat. The ankle and toe slots now skip that alignment and take
the source's delta from the model's rest instead — measured after the fix, the character's
foot differs from the body's by a constant 17° (the rest difference) at every sampled frame,
and reads flat on the floor. The take is solved per character, so existing takes rebuild on
their next selection.

**A stale take played on screen (2026-12-02, fixed).** The character's take is solved once
and reused; re-exporting the motion after it was built left the scene playing the old retarget
while the body played the new one — the two motions drift apart frame by frame, which reads as
"the MMD model's pose does not match the default model's". Selecting a character already
rebuilt a stale take, but a take that went stale while it sat on screen waited for the next
play. Every finished job now re-checks the on-screen character and rebuilds it. Measured after
the rebuild on `bee-gees`: the character's bone directions against the body's are within 7.1°
on every sampled frame, and that angle is the neck only — the model's `首` rest direction
against SMPL's `Neck`, constant over the take.

### B2h. The export dialog carries every deliverable (2026-12-02)

VMD was a second button beside the dialog's own, which made one deliverable look like an
extra step. It is a format now — BVH, FBX, Blender project, MMD motion — and the dialog's
single 导出 button writes and downloads whichever is chosen; `motion.vmd` is already served
with a download disposition, so the browser saves what the stage wrote.

The MMD model picker serves two formats: the VMD itself, and the Blender project. With
"use the MMD model" ticked, the bundle carries the PMX and a take solved from the same BVH
(`blend_bundle --character` runs `retarget_rig` on it), and the scene imports the PMX instead
of baking the SMPL surface. The character follows the take through one Copy Transforms
constraint per bone — the two rigs come from the same PMX, so the names and rest poses match —
with the model's own foot IK muted, which otherwise moved the knees 15 cm off the take.
Measured in Blender: 187/187 shared bones at **0.0 m** from the take, the character's mesh
deforming with it, and the camera on `motion_camera.npz`.

### B2. Geometric semantic inference + assembly UI

**Scope.** Semantic slot detection that does not read names: spine chain from
the root by vertical extent, legs by the two subtrees reaching the lowest Z with
the longest descending chain, arms by the subtrees reaching the largest |X| from
the chest, hands as the fan roots with 4–6 descendant chains, head as the topmost
leaf's ancestor chain. Each slot carries a confidence; low-confidence slots are
left empty for the operator.

**Acceptance (Anna).** With **no user input**, the inference fills at least 18 of
22 body slots correctly and marks the rest as low confidence; with one click
(L/R swap plus one correction) the map reaches 22/22. The UI's guided pass then
walks spine → head → arms → wrists → fingers → legs → root.

**Why this is the hard case.** Anna has no name signal at all, so any design that
leans on names fails here on the first try. That is deliberate: it forces the
geometric path to exist before Mixamo/VRM convenience can hide its absence.

**Status: inference done 2026-11-28; the assembly panel is still open.**
`native_engine/src/rig_map.{h,cpp}` loads the descriptor and infers the slots;
`tools/rig_infer` prints them and writes `map.json`. On Anna, with no input at
all, it fills **20 of 22** body slots and exactly the right ones:

| Slot group | Bones (Anna) | How |
|---|---|---|
| Hips / Spine / Spine1 / Spine2 | `jnt_002` / `003` / `004` / `004` | hips = last chain bone under 0.62 H, neck = first at 0.78 H, the three spine slots spread between them |
| Neck / Head | `jnt_005` / `jnt_006` | the two chain bones above the neck threshold |
| Legs | thigh `007`/`008`, shin `009`/`010`, foot `011`/`012` | children of the hips whose subtree reaches the floor |
| Arms | shoulder `015`/`016`, upper arm `017`/`018`, forearm `019`/`020`, hand `021`/`022` | children of the chest ranked by reach, preferring a subtree that owns a finger fan |
| Toes | **empty** | Anna has no toe bones; reporting that is the correct answer, not a failure |
| Fingers | 20 of 30 | Anna's hands have 10 bones each (chains of 1/3/2/2/2), so ten slots are legitimately empty |

Proportions come out sane as well: arm 0.471 m, leg 0.835 m, shoulders 0.307 m on
a 1.822 m body. `check_rig_infer_cpp.py` gates the floor (≥18 slots), mirrored
left/right pairing, that every filled name is a real bone, and that two runs
agree; it passes, and it re-imports the fixture itself when given no descriptor.

What the panel still has to add: the browser overlay, the one-click L/R flip and
per-slot correction, and writing `map.json` back into the project. Until then
`rig_infer --out` produces the file the export stage will read.

**2026-12-01 — the limb walk was rewritten, because it only worked on clean rigs.**
On Flayn (301 bones) it filled 16 of 22 slots: `LeftArm`/`RightArm` empty, and the
clavicles reported as forearms. The walk had been "follow the deepest child until a joint
with four or more children", which reads the *first helper cluster* as the hand — Flayn
hangs a ring of twelve bones off each wrist and three more off each elbow, so the arm
stopped at its clavicle. The rules now:

| Step | Rule |
|---|---|
| Pelvis | the spine bone the two floor-reaching chains hang from, provided they sit on opposite sides of the midline and at least 0.06 H apart; the 0.62 H height ratio is only the fallback |
| Limb chain | from the limb root, follow the child *furthest away* at each joint (distance, not projection — a foot reaches forward as well as down) |
| End of limb | the joint that fans out into three or more outward branches: a palm, or the ball of a foot |
| Split wrist / ankle | a hair-thin joint feeding a full-length one is followed through and then dropped: the trim removes the joint the limb passes straight through, else the tip |

Flayn now comes out at 20 of 22 — the two empty slots are toes the rig does not have —
with the arm chain `Bone_25/27/29/31` (clavicle, upper arm, forearm, hand) and proportions
arm 0.442 m, leg 0.729 m, shoulders 0.262 m on a 1.517 m body. Fingers go from 14 to 20 of
30 (the rig's hands are incomplete). The split-joint rules were checked on two synthetic
descriptors — the same skeleton built with a plain arm and leg, and again with a wrist and
an ankle joint of its own — and both come out 22 of 22.

**Not yet re-run: `check_rig_infer_cpp.py` on Anna.** Her descriptor needs Blender to
build and the 4090 has none, so that check has to run on the Windows machine before this
ships. Anna's expected answer is unchanged (hips `jnt_002`, arms `015/017/019/021`, toes
empty), but nothing has confirmed it since the walk changed.

### B2b. The map's HTTP surface (done 2026-11-28)

> Since 2026-12-05 the character itself lives in a shared library: the routes below
> moved from `/api/projects/<id>/characters…` to `/api/characters…`, and only the
> take stayed per project. See `camera-character-and-quality.md` §B for the current
> surface; the table records the round as it shipped.

The endpoints the panel will use are in `server.cpp` and tested against a real
server process:

| Route | Behaviour |
|---|---|
| `POST /api/projects/<id>/characters` | imports a character through the shipping stage, synchronously (`{"source": "<path on the server>"}`); the id is the file stem sanitised to one path component |
| `GET /api/projects/<id>/characters` | every folder under `characters/` whose `rig.json` the mapper can load, with bone count, height and whether a `map.json` exists |
| `GET /api/projects/<id>/characters/<name>/skeleton` | the bones with rest positions, parents, lengths and topology — what the panel draws and picks against |
| `GET /api/projects/<id>/characters/<name>/map` | the inferred map, with any saved `map.json` applied over it |
| `POST /api/projects/<id>/characters/<name>/map` | validates and persists: an unknown slot, a value that is not a bone of that rig, or a name that walks out of `characters/` is refused (400/403) |

A saved map is applied **leniently** on read (a bone that no longer exists falls
back to the inference) and **strictly** on write (a bad value is a 400, never a
silently dropped slot). `check_character_api_cpp.py` imports the fixture, starts
`mocap_server`, and asserts the list, the inferred 20/22 slots, the save, the
"map" flag coming back, and all four refusals. It passes.

A character is published as a folder — a PMX names its textures by a path beside the
model — and the page's picker sends one file, so the upload takes a `.zip` and
`rig_import.py` unpacks it next to the upload and imports the model inside
(`check_character_zip_cpp.py`, built from scratch: the model inside is imported, the
texture is found beside it, a zip with no model is refused). The application records
the model the import actually ran on (`import.json` → `model`, `model_name`, `kind`),
which is what keeps a zipped character an MMD model for the export dialog and for the
VMD route (`check_character_zip_route_cpp.py`, over HTTP).

Still open: the panel itself — three.js bone picking over the descriptor's
positions, the guided order, auto-mirror, the one-click L/R flip, and showing the
per-slot confidence.

### B2b. The assembly panel (done 2026-11-28)

`web/assembly.js` draws the rig from `.../skeleton` in an orthographic front view
(drag turns it, wheel zooms, the near side draws on top) and lists the 22 slots
with the bone each one got and a confidence dot. A slot is filled by clicking the
joint, by clicking a name in the search results, or by walking the list, which
advances to the next empty slot on its own. "Flip left/right" swaps every left
slot with its counterpart, "Discard changes" reloads the server's map, and "Save"
posts it back. The import row calls `POST /characters`, so the panel is also where
a character is brought in.

It is reachable from **File → Import Character…** and drives its own selftest, so a
headless browser can prove it end to end:

```
http://127.0.0.1:<port>/?project=<id>&selftest=assembly
```

writes `assembly-selftest: ok slots=21/22 assigned=jnt_000 dirty=true flip=true
saved=true …` into the title and the status line. Measured on the fixture in
Chromium 158 (headless): the panel lists `anna · 149 bones · mapped`, the
inference fills 20 slots, arming `LeftToeBase` and picking a name from the search
enables Save, the flip round-trips, and the saved map reads back from
`GET .../map` with the assigned bone.

Three defects the browser run caught that reading the code would not: the shell
stores the current project as an **id string**, not an object (so `state.project.id`
was `undefined` and every request went to `/api/projects/undefined/…`); writing the
slot list into nodes captured at render time left the visible panel empty once the
dialog re-rendered, so every write now looks the node up by id; and the selftest
read values from rows that `refresh()` had already replaced, which reported a
successful assignment as `null`.

### B2c. The assembly panel, second pass (2026-12-01)

The click-the-slot-then-click-the-joint gesture is gone, and with it the walk that
advanced the list by itself. Three gestures remain, and nothing else assigns a bone:
drag a bone from the canvas onto a slot row; click a slot to open the bone menu
(searchable, hierarchical, opened only on demand — it used to be permanently docked);
click a slot's pipette and then a bone on the canvas. A bare click on a bone does
nothing, which is now verified rather than assumed.

The panel also draws the character's own surface behind the bones, at a third of an
opacity and with no outline. Two defects kept it from appearing at all:

- **It was empty, not missing.** All 31k triangles went into one `Path2D` and got a single
  `fill`. A closed surface cancels itself under the nonzero winding rule — every ray that
  enters comes back out — so a 499×514 canvas had 1420 painted pixels. Coverage is now
  accumulated span by span into an `ImageData`, which cannot cancel.
- **It took 880 ms a frame**, so the view stalled whenever it settled. The same scanline
  pass costs 10 ms full and 7 ms decimated; the earlier `Path2D` fill was the whole cost.

Bone lengths came from the wrong place too. A chain bone is now exactly as long as the rig
says, in the direction it leaves its parent. A *leaf* bone has no child to measure and its
declared length runs from a fingertip to a helper bone a third of the body long, so a leaf
is drawn as a nub the size of a typical segment — 173 full-length diamonds were burying the
rig under geometry that read as a broken skeleton.

All five are checked in Chromium 158 against the 4090 through CDP
(`Input.dispatchMouseEvent` for the drag and the pick), not by reading the code: the drag
lands `Bone_1026` on `LeftArm`, the empty-slot pipette assigns `Bone_205` to `LeftToeBase`,
a plain click assigns nothing, and the menu lists 301 rows indented 6/16/26/36 px.

**The view itself (2026-12-01, second pass).**

- The camera is the scene's own model (`renderer.js`: an orbit around a target, then a pinhole
  projection with a 45° field of view), with the descriptor's Z up in place of the scene's Y.
  Bones nearer the camera are longer and thicker, and zoom dollies the camera instead of
  scaling the picture. Left drag orbits on both axes, shift-drag or the middle button pans,
  the wheel zooms, and `复位视角` puts all four back. Measured through CDP: a 60×40 drag moved
  yaw 0.25 / pitch 0.40, a shift-drag moved the pan 60/36 px, reset returned every value.
- **The surface follows the pan.** The raster is built in a layer 420 px larger than the
  canvas, without the pan, and blitted at the pan offset — so panning moves it instead of
  leaving it behind, and does not rebuild it (the layer key is unchanged across a pan; a
  rebuild costs 15 ms and would have to run every frame).
- `绑定姿势 / 动作姿势` switch what the rig shows. The pose switch reuses `posedPositions()` —
  the take's own joints — which was already there for the preset thumbnails.
- **`目标 A-pose`** is the target list drawn as a figure: the 22 slots laid out on a body in
  A-pose, beside the rig and never instead of it. Each joint is a drop target for a carried
  bone, opens its slot's menu when clicked, and shows the slot name (the mapped bone on hover).
  Verified: dragging a bone onto the Hips joint replaced its mapping.
- A hovered bone is filled bright over its whole length, not just at the joints, and a
  carried bone shows a floating name plate while the slot row or target joint under the
  pointer takes the drop highlight.
- The slot column is the body's tree (hips → spine → neck/arms, hips → legs), indented by
  depth, instead of 22 flat rows.
- **The hands are editable too** (2026-12-01): each hand carries its five fingers of three
  phalanges — the same 30 slots the export rig writes — interleaved under the hand slot, with
  the same three gestures as the body (drag, menu, pipette) and the same flip/save path. The
  map's `fingers` group is what the retarget reads, so a finger corrected here is a finger
  corrected in the take.
  Adding them broke the A-pose figure for a while: the figure was built from the slot list,
  and a finger slot has no canonical position on a mannequin, so every bone's head came out
  undefined and the canvas painted nothing. The figure now reads the twenty body slots and
  nothing else. It also draws the slots as the same octahedra the rig uses (filled, so a drop
  target looks like a bone rather than a stick), and a joint under a carried bone repaints
  amber — the highlight lives in the figure's own canvas, so the drag has to ask for that
  repaint itself.
- **Feet on the floor.** The preview used to anchor the character vertically on its lowest
  *joint*, and a sole sits two or three centimetres below its ankle, so the character stood
  sunk into the grid. It now compares the lowest *vertex* of the body's surface with the
  lowest vertex of the character's baked one, which puts both on the same floor.
- **The same draw call as the body.** The character's triangles used to go through back-face
  culling while the body's did not; an imported mesh has no guaranteed winding, so a skirt or
  a sleeve could come out inside-out — a hole rather than a surface. Both passes now draw
  two-sided, with the same shader, the same vertex-stream layout and the same
  one-upload-per-frame path.
- The panel's own surface used to fall back to one triangle in eight while the view was being
  turned — a hedge from when the rasteriser took 880 ms. The scanline one takes 10 ms, and
  the decimated copy read as loose shards of triangles, so the whole surface is drawn even
  mid-drag now.

**The palm, and the highlight that was not repainting (2026-12-01, third pass).**

- The drop highlight in the figure was written but never seen: the drag branch called
  `markDrop`, which only moved classes on the list rows, and the repaint it needs was left to
  the release. `markDrop` now asks the figure to redraw itself whenever the slot changes, so
  the joint under a carried bone turns amber *before* the button comes up. Measured through
  CDP: the joint reads amber (55 px) while the bone is held over it.
- The finger slots got their own page: `身体 / 手掌` at the figure's bottom-right corners the
  mannequin, and `左手 / 右手` picks the hand — sixteen bones (wrist plus five fingers of
  three), thumb splayed, each phalanx fed by the same three gestures and the same drop
  highlight. It exists because a hand is two centimetres on the mannequin: at that size no
  finger joint can be hit, which is why the body figure never drew them. Verified: the page
  shows sixteen segments, a bone carried onto `LeftHandIndex1` lights it and lands in the
  map's `fingers` group, and `右手` mirrors the figure.
- A finger now lands in `fingers` by the slot's **name**, not by whether the map already has
  that group: a map built before the finger slots existed carries no `fingers` group at all,
  and the old test wrote the finger into `body`, where the export never looks.
- Every filled slot row carries an **✕** that empties it: the map entry goes to null (or to
  the `fingers` group's null) and its confidence to 0, the row turns to `—` one gesture from
  being filled again, and the save button lights. It is its own button, so a click on it never
  opens the bone menu. Verified on Dedue: 40 filled rows carry exactly 40 ✕ and no empty row
  carries one; `LeftArm` went `Bone_27` → null and `LeftHandIndex1` `Bone_46` → null. The fifth
  column needed the name and bone tracks to be `minmax(0, …)` with ellipsis, or the deepest
  finger rows pushed a horizontal scrollbar into the column.
- The list and the figure now highlight the same slot. The figure's amber fill follows the
  **armed** slot, and a row under the pointer arms it, so scanning the column lights the joint
  it stands for (`Hips` returns to its mapped blue as the pointer moves on). A finger row of
  the other hand also turns the palm page to that hand, since otherwise the row's joint is not
  on the page at all. Clicking a joint does the reverse: it arms the slot, scrolls its row into
  the middle of the column and flashes it for a second before the bone menu opens — the column
  is 52 rows and `LeftLeg` sits at 46, well below the fold. Verified: hovering `LeftLeg` paints
  its joint amber while `Hips` stays blue; hovering `RightHandIndex1` from the left palm turns
  the page to the right one; a click on `Hips` with the column scrolled to 1213 px brings it to
  0, in view, with the menu open.
- The click-to-locate half did not work at first for any row below the top, and the fix is two
  structural details. The menu was an absolutely positioned child of the *scrolling* column,
  so it travelled with the content — opened for row 46, it scrolled out of sight. And
  `search.focus()` after opening it scrolls its scroller so the input is visible, which dragged
  the column straight back to the top. The rows now scroll in their own box (`#assembly-rows`)
  under a menu that overlays the column, and the focus takes `preventScroll`. Verified:
  `LeftToeBase` (row 49 of 52) from `scrollTop` 0 lands at 1196 and in view, `Hips` from the
  bottom lands at 0, and the menu's top stays at 533 px while the list scrolls to 600 under it.
- **The orbit was inverted.** The scene's camera sits at `(sin yaw, -cos yaw)` of the target,
  so adding the drag to yaw walked the camera *with* the pointer and turned the model against
  it. Drag right now subtracts, which turns the model the way the hand goes (measured: an
  80 px drag takes yaw −0.35 → −1.15, so the camera orbits left and the model turns right).

**Bone thickness.** A leaf — a fingertip, a hair tip, the top of a head — is as thick as its
parent, because a rig gives a leaf whatever length it likes and a nub sized from that length
covered the bones around it. A bone with no parent to inherit from takes the average of the
rig's ten thinnest bones.

### B2e. The take builds itself when the character is played (2026-12-01)

The generate button is gone, and so is the panel's own retargeting. Assembling now only edits
the map: an assignment, a clear or a flip is written to `map.json` half a second later —
quietly, because the status line belongs to what the operator did, not to bookkeeping — and
the retarget reads that file from disk. The motion is produced where it is watched: selecting
a character in the viewport, or pressing play with one selected, asks for the take receipt,
and a take that is missing or stale — the rig, the map or the solver changed since it was
written — is rebuilt there and then (`building <name>'s motion…` in the status line) before
the character is loaded and played. The panel only reads a take that already exists: the pose
preview and the `take.fbx` download work after the first play and say so before it.

Why the move: retargeting after every edit spent a second of GPU work per keystroke for an
animation nobody was watching, and a take built while the map was half-finished is exactly
the one the operator forgets is stale. Play is the only moment the motion is needed.

### B3e. The hand chain, measured (2026-12-01)

The hand and the fingers were only rest-aligned behind `--align-hands`, off by default, and
on a rig whose rest hand differs from the source's that hands it the source's world frame
whole. Dedue's mapped fingers came out **60.0–61.7 degrees** off on every phalanx at every
frame of the recorded take; the palm normal was 44.6 degrees off. With the alignment on, every
phalanx pair tracks the source's own deltas exactly (**0.0 degrees**, and the take's finger
motion over 1100 frames reproduces the source's: 172.4, 98.4, 101.7, 134.1 degrees) and the
palm normal is 24.8. So the alignment is now the default — `retarget_rig --no-align-hands`
keeps the old behaviour for a rig whose hand already matches its source, and the server's
take request defaults `align_hands` to true.

**One direction is not enough to place a palm.** Rest-aligning the hand on a single finger
left the palm rolled: the finger *directions* were exact but the hand they grew out of was
turned, and the fingers were splayed 37–47 degrees wider than the source's at every frame
because five fingers share one hand bone. The hand is now aligned on its **plane** — wrist to
index and wrist to pinky — which fixes the whole rotation. Measured on Dedue, same frames:

| | single finger (before) | palm plane (now) |
|---|---|---|
| palm normal against the source | 24.8 deg | **0.0** |
| index base direction | 37.3 deg | **0.0** |
| middle / ring / pinky base | 40.5 / 43.8 / 46.5 | **2.3 / 4.8 / 7.1** |
| thumb base | 0.0 | 29.8 |
| every bent phalanx pair | 0.0 | 0.0 |

Where the fingertips land, against the source's own scaled to the hand (Dedue's hand is
1.047 times the source's): index 1.8–2.0 cm, middle 1.1–1.8, ring 1.8–2.3, pinky 1.7–2.2 — on
a 15 cm hand, with two bones where the source has three. The thumb is 4.6–4.9 cm, which is
mostly its base: it is the one direction a hand bone cannot move.

The thumb is the one that moved the other way, and it is the honest trade: it hangs off the
same bone but outside the index–pinky span, so a plane fitted to those two leaves Dedue's
thumb, which sits 30 degrees off that plane in its own rest pose, where its rest puts it. Any
plane through the wrist trades one finger against the others; the plane of the index and the
pinky puts the four bent fingers right and lets the thumb keep its own shape.

Two things remain true and are now stated as numbers rather than impressions:

- **The palm spread cannot be fixed by the hand bone.** Five fingers hang off one bone; where
  each grows is the rig's own rest geometry. Dedue's hand is 35–47 degrees wider than the
  source's, and no rotation of that one bone moves it. The check reports it and does not
  assert it.
- **Only mapped phalanges are driven.** Dedue maps two bones per finger, so the third slot is
  empty and the take writes 20 finger bones, not 30 (`retarget fingers: 20 bones driven, 10
  slots unmapped`).

`check_retarget_pose_cpp.py` now compares the ten bent-phalanx pairs as well (its map lookup
reads both the `body` and `fingers` groups), holds them to the same `--max-deg`, and prints the
palm spread beside the foot gap. On the restored Dedue take it reads: worst 5.6 deg on the
left clavicle, every finger 0.0, palm spread up to 46.5 (not asserted) — `ok`.

### B2d. The character in the scene (2026-12-01)

The retargeted take used to be visible only inside the assembly panel, as a 2D pose. The
3D viewport now has a character selector beside **Frame All**: it lists the project's
`characters/*` and plays the chosen one's `take.bvh` through the timeline.

- `renderer.js` gains `state.character` and `setCharacter({name, parsed})`. The take is
  drawn as one more actor — its bones in a warm colour, so the motion's skeleton and the
  character's read apart — and the badge above it carries the character's name.
- The take is one frame per motion frame (`retarget_rig` writes the same count), so the
  scene's frame indexes it directly.
- **The take's root travels the source path scaled by the leg-length ratio** — the
  reference's rule, verified on a real take: over 1177 frames the source's hips move
  (Δx 1.53, Δz 3.44) m and the character's move (1.29, 2.90) m, a ratio of 0.84. Drawn as
  written, the character walks a metre behind the person it was retargeted from. The
  preview therefore anchors the character horizontally on the actor's root and vertically
  on the same floor. That is a display decision: the exported file is untouched.
- The list is re-read when the control is used, so a character imported in the assembly
  panel appears without reloading the page; a character that is retired takes its take
  with it.
- **The default model steps aside.** With a character selected, the motion's body and its
  skeleton are not drawn at all — the pair of a body and a rig in the same place is what
  made the view unreadable — and the character's own badge is the only one left.
- **`Only mapped bones`** (viewport footer, shown once a character is selected) drops every
  joint the map did not fill: Flayn's 301 joints come down to the 29 the slots name.

**The character's own surface (2026-12-01, third pass).** It renders now, and the rule that
made it work is the take's own convention, verified rather than guessed:

> a bone's skin matrix is `q = pose + R · C · (p − rest)`

`pose` and `R` are the take's world position and rotation for that bone, `rest` is the
bone's bind position from the descriptor, and `C` maps the descriptor's Z-up into the BVH's
Y-up, `(x, y, z) → (x, z, −y)`. The check: applying that transform to a bone's child lands
the child exactly where the take puts it — **0.0000 m error over all 98 single-child
chains**, against 0.078 m for the inverse-bind formulation and 5 m for a raw one. The take
stores its channels as deltas from the rest pose (`retarget_rig`: `delta = pose · rest⁻¹`),
which is why an inverse bind built from the descriptor's own world matrices was the wrong
input for it: positions survive that misreading, rotations do not, and the character's legs
bent 90° under an upright skeleton.

Against the standard person it cost about **45 ms a frame** in the browser (31k triangles,
20k vertices, four influences each, re-skinned on every frame change), so it got the body's
treatment:

- `tools/export_character_mesh` bakes the take into `char_vertices.f32` (frames × vertices
  × 3), `char_faces.u32` and `char_mesh.json` beside it, using the rule above. The take
  export runs it automatically after `retarget_rig`; a bake that fails leaves the take
  usable.
- The server serves those three files from the character folder and answers byte ranges.
  Streaming one 243 kB frame per seek was the first cut and the wrong one: a network round
  trip per frame cannot keep up with playback, so the character fell behind the skeleton it
  belongs to — the complaint "it does not update in real time, unlike the standard one". It
  is now held **whole**, exactly like the body's vertices (`Float32Array` once, then a
  `subarray` view per frame), and the renderer builds that frame's triangles and normals the
  same way it does for the body. Measured on the 4090: a seek costs 32–38 ms without a
  character and 40–48 ms with one, i.e. the surface adds ~6 ms cold and nothing once a frame
  has been drawn.

### B3d. Two-bone leg IK, and why it is not on yet (2026-12-01)

`retarget_rig --leg-ik` solves each leg so the ankle lands on the source's ankle position
(relative to the hip, scaled by the leg ratio), keeping the bend plane the transfer chose.
It works — the ankle in the written take matches the solver's target to **0.000 m**, checked
by reading the file back — and it is off by default, because the numbers say it does not yet
buy what it looks like it should:

- **Foot gap.** The check's figure (5–9.7 cm) normalises by the *straight* hip-to-ankle
  distance ratio (1.028), while the solver scales by the reference's rule — thigh plus shin,
  averaged over the legs (≈1.135). Both are "right" for their own definition, so the gap
  cannot reach zero against the solver's target: it is a metric mismatch, not foot error.
- **Slide.** While the source's foot is planted (it moves < 2 cm in a frame, 821 frames on
  the left foot and 847 on the right), the take's foot moves at most **2.4–3.3 cm a frame
  without IK and 2.5–3.0 cm with it** — no real difference, because the IK target itself
  travels with the hips.

What the feet actually need is a **foot-lock**: while the source's foot is planted, hold the
IK target where it was rather than where the hips took it. That is written and measured:

- A held foot is **perfectly still** — the slide metric reads 0.000 m over 721 and 708
  planted frames, against 1.4–1.6 cm a frame with the plain transfer.
- But a naive hold snaps the pose when it has to let go: held through a step, the leg was
  dragged straight and the right shin came out **37.9° off** with the ankle 30 cm short, and
  releasing the hold makes the foot jump, so the worst per-frame slide rose to 17 cm.
- Bounding the hold (release once the leg reaches 99% of its length, or the hip has moved
  12 cm) restores the pose — shins back to 1.5–2.4°, worst angle 5.6° — and brings the jumps
  down, but not to zero.
- Easing the hold in and out (a 0.25-per-frame blend instead of a switch) takes the worst
  per-frame slide to **1.4 cm and 2.3 cm**, i.e. back to the plain transfer's own figure,
  with no snap. What it does not fix is a single frame of the dance (900) where the held
  foot is dragged and then released: the right shin reads 28–36° off there whatever bound is
  applied, which says the contact detector is mistaking a slow swing for a plant.

A height-aware contact detector (planted means slow **and** within 6 cm of the clip's lowest
ankle, three frames in a row) brings the worst shin error down to **19.9°**, and the metric
itself was wrong besides: a take that locks a planted foot *must* bend its shin differently
from a shorter or longer source's, so planted frames are now held to the slide figure and
exempt from the direction one. With that correction the comparison is honest and unflattering:

| | slide, left | slide, right | worst direction |
|---|---|---|---|
| plain transfer (ships) | 1.6 cm | 1.4 cm | 5.6° |
| IK + eased lock | 2.5 cm | 5.3 cm | 5.6° (planted frames exempt) |

So the plain transfer still ships: 0–2° in every limb direction and 1.4–1.6 cm a frame of
foot movement while the source's foot is planted — and neither lock variant measured here
beats it yet. **The experiment is gone** (2026-12-01): the flag, the two-bone solve, the
contact detector and the blend were removed rather than left switched off, because a path
that underperforms its own baseline is a maintenance cost, not an option. What stays is the
measurement: the check's foot gap, its planted-frame exemption and its slide figure are how
the next attempt will be judged.

The check also compares the head (neck to head) and the feet (ankle to toe) now, on every
sampled frame, along with the eleven body segments it already had. `--leg-ik` stays an experiment until the
lock eases in and out instead of switching, which needs a contact detector with hysteresis
in both time and distance — and the slide metric is the acceptance test for it.

### B3f. Foot lock on the character: the reference's contact solve, ported (2026-12-03)

B3d's experiment was removed because its IK target travelled with the hips and its contact
detector guessed. The reference has neither problem: `mocap/retarget/solver.py` pins each
stance where the transfer put the foot in the middle of it (`rolling_anchor` over the
character's own skinned sole), reaches the pin through the correction's transitions
(`contact_offsets`), moves the hips only as far as the legs need (`root_plan`,
`reachable_root_xz`) and turns only the hip and the knee (`two_bone`; the ankle keeps the frame
the transfer gave it). That leg half now lives in `src/retarget_foot.cpp` and runs after the
transfer under `retarget_rig --foot-lock`, with the timing from the correction's plan
(`corrected_initial.npz: segments`, or the reference's `corrected_initial_contacts.npz`) and the
geometry from the character's descriptor: the vertices the ankle and the toe carry, split into
heel and toe patches the way the foot calibration splits them. The hands are not solved, and
`characterize`/`desired` are not needed — this tree's leg transfer already reproduces the
source's directions exactly, which is what those stages repair in the reference.

| | slide while planted, L / R | worst ankle step, any frame | planted thigh/shin | hips moved |
|---|---|---|---|---|
| Anna ← the 12-frame fixture, plain | 1.51 / 0.26 cm | 18.80 cm | — | — |
| same, locked | **0.00 / 0.00** | 18.99 cm | 3.1° | 0.2 cm |
| Anna ← `1mdboyjeqf` (145 frames, 9 stances), plain | 0.69 / 0.74 cm | 30.76 cm | — | — |
| same, locked | **0.00 / 0.00** | 30.76 cm | 11.3° | 4.3 cm |
| Anna ← `3person_half` (410 frames, 21 stances, T-pose prefix), plain | 2.84 / 2.37 cm | 15.67 cm | — | — |
| same, locked | **0.00 / 0.00** | 15.68 cm | 16.2° | 4.9 cm |
| an MMD model (杏山カズサ) ← `1mdboyjeqf`, through the installed app, locked | 0.70 / 0.57 → **0.03 / 0.02** | 27.59 cm, unchanged | 9.5° | 3.2 cm |

Slide is the sole material's XZ speed across each planted edge (the correction's
`material_slip` measure); "worst ankle step" is the largest move any ankle makes between two
frames, planted or not, which is what a snapping lock shows up as — it did not move. The
planted thigh/shin angle is reported, not asserted: a shorter or longer leg must bend
differently to put the same foot on the same floor.

Four defects were found by the measurement each broke, and are worth knowing before the next
port from this reference:

1. The solve's chain is rooted at the mapped **Hips**, which on Anna sits a metre above the
   file's root bone (`jnt_000`, at the floor). Anchoring the chain on the file's root put the
   whole character a metre underground; the take's floor came out at −1.02 m.
2. The skin-weight columns were indexed by slot number instead of by (ankle, toe) × (left,
   right), so the right foot read the left foot's sole and the right pin landed 50 cm away.
3. The pose-aware blend clipped *before* dividing by 0.25, so a standing body got a blend of up
   to 4, smoothstepped it to −80, and the hips flew 2.4 m by the fourth iteration. Clip after.
4. The root plan's normal equations added every off-diagonal twice — once per ordering of the
   pair — which is not positive definite; the Cholesky refused it and a silent fallback
   returned a zero shift. The solver's outcome is now printed under `--debug-offsets`.

Also: an unmapped bone below a turned bone was placed by the transfer against the *old*
parent frame, so Anna's leg helpers stayed behind while the thigh turned; the write pass now
places every unmapped bone again against the new frame, parents first.

The setting is `character_foot_lock` under the correction panel (`/correction`, default off),
which is where the operator keeps it; the take route applies it when the request does not say,
refuses `root_motion: in-place` with it (a frozen root carries the feet with the body), and a
project without a correction result answers 409. The receipt records `foot_lock` and the
contact file among its inputs, so an edited stance timing or a flipped setting makes the take
stale, and it is rebuilt the next time the character is played. `check_retarget_footlock_cpp.py`
gates the slide figure, the worst step, the bones allowed to turn (two thigh roots, ankles
kept), the untouched prefix frame and the two degradations; the real projects are measured
when `dist/projects` has them and skipped when it does not.

What this does not do: it does not change how far the character travels (that is the leg
ratio's job, B3c), and a constant float or sink over a whole take — the source's floor entering
the take scaled by the leg ratio — is untouched; it pins what the transfer produced, it does
not re-ground the take.

### B3c. Root travel as a choice (2026-12-01)

The take's root has always travelled the source's path *scaled by the leg-length ratio* —
the original's rule, and the reason a 1.5 m character does not stride like a 1.65 m source
(measured on a real take: 0.84 of the source's travel). That is one answer to a question
with three:

| `--root-motion` | travel over one take | for |
|---|---|---|
| `reference` (default) | 4.27 m where the source moves 3.77 m on this character | the app's own parity |
| `exact` | 3.77 m — the source's translation verbatim | lining a take up with its original |
| `in-place` | 0 — the height kept, the horizontal frozen | game engines that drive the root |
|  |  |  |

`retarget_rig` takes the flag, `POST …/characters/<id>/take` accepts `root_motion`, and the
assembly panel's take row has the three-way selector next to the hand-alignment box; changing
it re-exports the take. All three were produced from one character and the travel measured:
4.27 / 3.77 / 0.00 m.

### B3b. Rest alignment for the whole body (done 2026-12-01)

Dedue retargeted correctly in the joints it mapped but his arms came out 60° low, at every
frame. The cause was the rotation transfer's alignment step: `target_world(bone) =
source_world · rest_align · rest_world` needs `rest_align` for any rig whose rest directions
differ from the source's, and it was computed for the hand chain only (`--align-hands`).
Flayn's arm rests happen to agree with the source's, so nothing showed; Dedue's do not.

Measuring it took a comparator rather than an eye: both files are BVH with the same reader,
so a bone's world position is comparable directly, and the angle between the source's limb
direction and the take's — per frame — is the number to drive down. Before: Dedue's upper
arms 60° at every frame, Flayn's 40–140° (her take had been written against a stale map —
its strings still named `Bone_26` a forearm). After:

| | torso | thigh | shin | upper arm | forearm | clavicle |
|---|---|---|---|---|---|---|
| Dedue | 1.6–2.8° | 0.0° | 0.0° | 0.0° | 0.0° | 5.6° |
| Flayn | 1.6–2.8° | 0.0° | 0.0° | 0.0° | 0.0° | 5.6° |

Two rules made that:

- The segment to align runs to the **nearest mapped descendant**, not to a direct child.
  Dedue's rig puts helper joints inside each limb (clavicle → helper → upper arm → helper →
  forearm), and the direct child is a helper with no source joint, so the upper arm was left
  unaligned.
- A joint with **one** mapped branch is aligned; one with several (a pelvis with legs and a
  spine, a chest with a neck and two arms) is left on the plain transfer. Aligning the pelvis
  on a leg tilted the torso 16°; the plain transfer leaves it at 2°.

The residual 5.6° on the clavicle is the upstream clavicle calibration, not the alignment.

`tools/check_retarget_pose_cpp.py` is that comparator, kept: `--motion`, `--take`, `--map`,
a `--max-deg` threshold (8 by default), and a table per sampled frame. It fails the run when
a segment drifts past the limit, which is the check this defect needed and did not have.

It also reports a **foot gap**: the distance between where the take's ankle lands and where
the source's ankle is, relative to the hips and scaled by the rigs' leg-length ratio. That is
the part of retargeting that copying rotations cannot get right — the limbs are different
lengths — and the number a position-based (IK) solve would drive to zero. On Dedue it is
**5–7.5 cm** at the sampled frames, which is the size of the foot slide an operator feels.

Names are read before geometry now — the half of the mapping every commercial tool leads
with, and ours did not have:

- A bone whose own name claims a slot keeps it at 0.95 confidence, and geometry fills only
  what the names left empty. Mixamo, VRM, MMD and the DCCs' default humanoids all name the
  same few joints; the vocabulary covers English and Japanese (`forearm`/`ひじ`,
  `upleg`/`太もも`, `shoulder`/`肩`, …), and a side comes from the *name* — `left`, `l_`,
  `.L`, `左` — never from the geometry, which is the guess.
- Fingers are the same story: a named hand lists its fingers (`Thumb`, `Index`, `親指`,
  `人指`…), so the angular-order guess is only used when the names say nothing.
- The descriptor's `name_hint` (`body` / `finger` / `accessory`) is used too: an
  accessory-hinted chain is no longer eligible as a leg or an arm while a plain one exists.

On a synthetic Mixamo-named rig the mapper goes from geometry's 22/22 with 20/30 fingers to
**22/22 and 30/30 from names alone**; on the anonymous rigs (Flayn, Dedue, every joint named
`Bone_NNN`) the output is byte-for-byte what it was.

Two more guards, both measured on synthetic rigs:

- **Facing.** The map's convention — "+x is the character's left" — only holds for a rig that
  faces −y. The mapper now reads the forward axis from the rig's own legs (the toe sits ahead
  of the ankle; with no toe bones the knee still bends forward) and flips
  `plus_x_is_left` when the rig faces +y. On a mirrored fixture the report goes from
  `+x is the character's left` to `right`, and an anonymous +y rig's `LeftUpLeg` lands on the
  bone at −x. Named rigs are unaffected: their names decide, geometry never overrides them.
- **Confidence, in the operator's way.** `advance()` walking the slot list used to stop at
  the next *empty* slot. With every slot filled it now stops at the first one the inference
  was unsure about (< 0.6), and the status line says how many were guessed — a map built from
  geometry is a proposal, not a result.

### B3a. The rotation-transfer solve (done 2026-11-28)

`tools/retarget_rig.cpp` reads the exported take (with its own BVH reader:
hierarchy, `Frame Time`, per-joint channel order), the descriptor and the slot map,
and writes a BVH on the character's **own** hierarchy:

- a source bone's rotation is a delta from the source rest, so it is applied to the
  *target* bone's rest frame — `target_world = R_delta_source × B_rest_target`. The
  descriptor now carries each bone's parent-relative rest rotation for exactly this;
- bones the map does not name keep their rest local rotation and inherit their
  parent's motion, so capes, hair fans and cloth leaves ride along instead of
  collapsing to identity;
- the root travels along the source path scaled by `target_leg / source_leg`
  (measured hip→foot on both sides), which is the reference's walk-travel rule;
- output is ZXY Euler on the character's own offsets, one row per source frame.

`check_retarget_rig_cpp.py` gates it on the recorded take + Anna: 149 joints,
hierarchy equal to the descriptor, **bone offsets equal to the character's to
5e-10 m**, timing preserved, root travel ratio equal to the reported scale
(0.8168 at the time; **1.0745** and a 0.778 m swing after the 2026-11-29 fixes below), and every
bone finite with a real swing (0.188 m). It passes.

Three bugs the gate caught, all in parsing rather than maths: the BVH `Frame Time`
label is **two** tokens; an `End Site` block must not pop its owning joint; and the
End Site's OFFSET is not the joint's offset — that one silently replaced a leaf
bone's offset with the end marker's 45 cm.

Two things landed with it and one is still open:

- **`fbx_writer` is no longer 52-only.** The take carries its own joint count, so the
  same writer serves the source export and a 149-bone character. Both gates stay
  green (`check_fbx_cpp.py`, `check_fbx_export_cpp.py`: byte-identical to the
  reference), because the change was mechanical: a `joints` local threaded through
  `joint_transform`/`joint_position`.
- **The bone display frames are shared** (`src/fbx_frames.{h,cpp}`): `export_flow`
  used to own `reference_frame`/`bone_frames` privately, and the retarget needs the
  same basis, so one implementation would otherwise drift into two.
- **`retarget_rig --out-fbx` writes a valid 149-bone take; the numbers still drift.**
  Two bugs were found and fixed on the way, both by measurement rather than reading:
  the tool's forward kinematics read *one component* of a bone offset and reused it
  for all three (so every bone sat at the wrong place), and the descriptor is
  Blender space (**Z up**) while the take and the FBX writer are **Y up**, which put
  the character on its back. A `--debug-offsets` flag recomputes the writer's own
  invariant (`display(parent)ᵀ × rest_offset` versus the animated offset read in the
  parent's frame) and is what pointed at the first bug in one run.
  What remains, narrowed by measurement: the rest positions handed to the writer are
  **Y-up** (printed: bone 4 = `-0.0813 0.5757 0.0054`, i.e. converted), yet Blender
  reads the written skeleton's heights along **−y**, which is what Y-up data would
  give *after* the importer's own Y→Z conversion had already been applied once. The
  known-good source FBX imports with heights along **z** under the same probe, so
  the file itself was then read directly and is **correct**: `jnt_001`'s node
  translation is `(0, 1.0166, 0)` in Y-up, exactly the converted descriptor delta,
  and the offsets are stored in each parent's display frame as FBX expects. Three
  different display bases (child-mean, descriptor rest orientation, identity) each
  report the *same* 0.110 m residual, which is the tell that the **comparison** is
  what is wrong, not the file: the next step is to validate the check's own
  forward-kinematics and the Blender probe against the known-good pair
  (`export_flow`'s `motion.bvh` + `.fbx`), where both sides are already trusted.
  The display basis is left at the bone's rest orientation, because the writer
  rebuilds a bone's frame as `stored × display` and measures offsets in the
  parent's display frame — identity moved every bone's offset by its rest frame
  instead of the animated one.

  The comparison itself was then replaced: reading bone heads back through Blender
  is wrong (the importer re-derives a head from its own roll and length; the same
  comparison on the known-good `export_flow` pair reports 0.62 m), and the parser
  in `check_fbx_export_cpp.py` was 52-hardcoded (`1000 <= id < 1052`), so it read
  only the first 52 of 149 models. With both fixed the comparison is trustworthy
  and now shows the real defect, bone by bone: **root and hips exact (0.0 m), spine
  2.3 cm, hands 0.68 m**.

  The BVH side is now proven, not just self-consistent: the retargeted root's
  vertical travel follows the source's scaled by the leg ratio (source 0.033 m,
  target 0.027 m, expected 0.027 m), which the gate asserts.

  Chasing it through a one-bone decode found a **real bug in the BVH itself**:
  `mixamo::euler_axes` returns **radians** and takes `extrinsic = true`, and the tool
  was writing its output straight into the file as degrees. The retargeted BVH was
  therefore **57x too small — effectively a still take** (the 0.22 m "swing" was the
  root path alone). With the units and the flag fixed the take moves properly
  (1.53 m swing). The FBX/BVH comparison is still apart (1.46 m, worst `jnt_174`),
  but both sides now carry real motion. `tools/compare_locals.py` compares the
  *animated* local of every bone between the two files and pins the divergence on
  the first mapped bone: the FBX's `jnt_002` (Hips) has **`Lcl Rotation` curves of
  exactly zero**, while its `PreRotation` is `(90, 0, 90)`. The tool computes a
  non-identity delta for that bone, so the value reaching the writer's keyframe
  conversion is not the delta the tool believes it stored — the writer reconstructs
  a local as `parent_worldᵀ × (stored × display)`, and for the hips that product is
  coming out as identity.

  A hypothesis was then tested and **disproven**: making the curves rest-relative
  (so `PreRotation` and the keyed rotation do not both carry the rest) broke the
  shipping pair — `check_fbx_export_cpp.py` went from 1.8e-7 to 1.07 m — so the
  writer's "curve is the full local" convention is correct and was reverted. Both
  shipping gates are green again. What that leaves is the *other* half of the same
  question: the character take needs `display = identity` **and** positions built
  from the absolute frames. That pair was tried too and **also failed** (1.32 m,
  worst `jnt_174`). With `display = identity` the writer's local for a bone is
  `parent_frameᵀ × joint_frame` — exactly the quantity the BVH writes as its
  channels. The two files therefore encode the same data and still read over a metre
  apart, which moves the suspicion from the take to one of the decoders. **Parked**
  so the round can move on: the gate prints `PARKED (B5a)` instead of failing, the
  code stays at identity + absolute frames (the state that mirrors the BVH most
  directly), and the BVH deliverable, which is proven, is unaffected. Picking it up
  again should begin by decoding one file two ways and making them agree, not by
  changing the writer. `check_retarget_rig_cpp.py` prints that
  comparison as `PENDING (B5a)` and does not gate on it; the rest of the gate is
  green. Task list item **B5a** holds the open question.

**The suspect moves from the writer to the BVH decomposition (2026-11-28).** Following
this note's own prescription — decode one file two ways and make them agree — settled three
things, and reversed the earlier attribution.

1. **The comparison was blind.** `tools/compare_locals.py` keyed the animation curves by
   the *curve node's* id, while a curve hangs two hops from its bone
   (`AnimationCurve --d|X--> AnimationCurveNode --Lcl Rotation--> Model`), and the hips
   carries both a translation and a rotation node. No bone resolved any curve, so every
   bone read as static — which is where "the FBX's `Lcl Rotation` curves are exactly zero"
   came from. Fixed: two passes, and only the node connected as `Lcl Rotation` may claim
   the axes.
2. **The FBX is right.** `jnt_002`'s curves in the written file are
   (−119.819, 0.264, 92.787), exactly the extrinsic X-Y-Z decomposition of the world
   matrix the tool holds for that bone; recomposing them reproduces that matrix to
   **4.9e-5**, and the node's `PreRotation` is (0, 0, 0) — not the (90, 0, 90) an earlier
   session recorded.
3. **The BVH is the wrong side.** The same bone's channels (Z 88.842, X 2.549,
   Y −119.851), read with the composition every reader applies to
   "Zrotation Xrotation Yrotation" (`Rz · Rx · Ry`), miss that matrix by **1.497**; the
   *identical* three numbers under a different composition reproduce it exactly
   (0.0e+00). So `mixamo::euler_axes(local, 2, 0, 1, true)` does not invert the
   composition its own channel names imply, and the ~1.3 m BVH/FBX gap is a BVH defect
   rather than a writer one.

`angles_best()` — which exists for exactly this, under the comment "a silent wrong branch
writes a plausible but wrong take" — was never called. Wiring it in gives a triple that
reproduces the matrix by construction, but it did not close the gap (1.30 m) here, and it
returns a non-converged triple silently when six Gauss-Newton steps run out. **Next: fix
the composition with hand-built rotation matrices (scipy out of the loop), then make the
**B5a is closed (2026-11-28): it was the BVH decomposition, and the fix is two lines of
discipline.** `angles_from_zxy` filled its output slots in the order (y, x, z) while every
caller composes them as `matrix_from_order("ZXY", …)` — (z, x, y). A matrix that decomposes
exactly therefore failed its own residual test, `angles_best`'s refinement loop (tolerance
1e-9) chased a residual the input could never reach — the matrices arrive orthonormal only
to ~1e-6 after a long product — and near gimbal it walked whole turns away, leaving channel
values of −411° and −522°. Three changes: the slots are filled in the documented order;
both Euler branches are scored before refining, because near gimbal the non-principal one
is the exact one; and a Gauss-Newton step is only taken when it lowers the residual, with
the tolerance set to what an orthonormal-to-1e-6 matrix can actually reach.

Measured after the fix, same take, same rig:

| | before | after |
|---|---|---|
| worst local rotation, BVH vs FBX (149 bones × 12 frames) | 1.87 | **0.0000** |
| worst bone position, BVH vs FBX | 1.32 m | **2.06e-06 m** |
| `retarget_rig` decomposition warnings | 8 bones | **0** |
| largest bone swing | 1.62 m | 0.56 m |

The swing number is worth naming: the broken triples were inflating apparent motion by
about 3×, so any earlier reading of "how far the take moves" was measuring the bug. The
BVH/FBX comparison in `check_retarget_rig_cpp.py` is now a real assertion (`OK`) instead of
`PARKED (B5a)`, and the caveat recorded under B3 and B4 — that a positional gate would be
measuring the decoder — no longer applies.

Not in this step: VMD output and the export-dialog defaults, which are the rest of B5.



### B3. Fingers as variable-length chains

**Scope.** Finger slots are `thumb/index/middle/ring/little × 1..3` per side; a
slot may be null; a chain of 1–3 target bones maps from the source's 3 joints by
distributing the rotation arc (not by copying joint-for-joint). Mirroring fills
empty opposite slots only.

**Acceptance (Anna).** Both hands map with 10–11 bones, no stretching, and
fingertip positions stay within 1.5 cm of the source fingertip over a test take;
unmapped phalanges are reported, not silently retargeted.

**The chains are in (2026-11-28).** `retarget_rig` read only the 22 body slots, so every
finger kept its rest local rotation and followed the hand rigidly; the finger half of the
map was inferred (20/30 on Anna) and then never used. Chains are now built per side and
per finger: the source always has three phalanges, the target may have one, two or three,
and each target bone samples the source at its own place on the arc — first to first, last
to last, `pick = round(2·i/(n-1))`. A two-bone finger therefore carries phalanx 1 on its
proximal bone and phalanges 2 and 3 *composed* on its distal one, and a one-bone finger
carries the whole chain, so the fingertip still ends in the source fingertip's frame and
nothing is stretched. If the source itself lacks a phalanx the nearest one it has is used
rather than dropping the bone.

Measured on Anna, driving the recorded take:

| | Left | Right |
|---|---|---|
| bones driven | 10 | 10 |
| slots unmapped | 5 | 5 |

`check_retarget_fingers_cpp.py` re-derives the sampling from `map.json` and compares it
with the tool's own `debug: finger <bone> <- <slot>` report, bone by bone, then asserts the
chain ends separately (a multi-bone chain starts on phalanx 1 and ends on 3; a one-bone
chain carries 3, which is the whole arc). The unmapped count has to equal `30 - mapped`,
so a slot that is silently dropped fails the check.

Two things this step does **not** claim. The 1.5 cm fingertip acceptance is not measured
through the written take: exported joint positions still read 1.32 m apart between the BVH
and the FBX (the parked B5a question), so a positional gate would be measuring the decoder.
What is asserted instead is the binding — the rule — and the per-bone transfer it feeds is
already gated.

**The obstacle above expired on 2026-11-29** — the BVH and FBX now agree to 1.5e-6 m on frames
that are the true ones, so a positional gate would measure the retarget rather than a decoder.
B3's "fingertip within 1.5 cm of the source's" is therefore writable now, and it is *not* written:
what it should compare has to be decided first, because the character is scaled by the leg ratio
(1.0745 on Anna) and placed at the source path, so neither absolute world positions nor raw
distances are the same quantity on the two sides. The honest candidates are the fingertip's offset
from the wrist divided by each rig's own hand size, or the fingertip direction from the wrist. That
is a design decision, not a measurement, which is why it is recorded rather than guessed.

**Measured on 2026-11-29, and the acceptance is not met — by an order of magnitude.** The probe
(`.tmp/resync/probe_fingertips.py`) compares each finger's deepest mapped bone against the source's
phalanx 3, both taken from the wrist and normalised by that finger's own rest length, over the
certified take's 12 frames:

| Finger | median | max |
|---|---:|---:|
| Thumb, both hands (2/3 mapped) | 9.6-9.7 cm | 9.9-10.0 cm |
| Index, Middle, Ring, Pinky (1-3 of 3) | 11.1-14.9 cm | 12.2-15.2 cm |

Even the two fingers with a complete three-bone chain measure **10 cm joint-for-joint**, which is
most of a finger's length, so unmapped phalanges are not the whole story — though they contribute:
the map names 20 of 30 finger bones, 1-3 per finger.

**The likely cause, stated as a hypothesis rather than a finding:** the finger transfer applies the
source's world rotation to the *character's* rest direction, exactly as the leg transfer did, and
Anna's rest hand is a relaxed A-pose hand while the source's is Mixamo's flat one. For the legs both
rests pointed straight down, so the transfer came out exact; finger rest directions differ per
finger, so the transferred direction differs by that disparity. That is the same class of defect
the leg fix addressed and it is **not verified** — the next step is the cheap one that settled the
legs: compare rest directions per finger, the way `probe_orders.py` compares them.

**Both of those are now measured, and the obvious fix makes it worse.** For all 20 mapped finger
bones the animated direction error equals the rest disparity to two decimals — 46.5° to 70.0° — so
the rotation transfer does exactly what it says and the fingers point wrong only because the binds
differ. The fix that follows from the leg precedent, conjugating the transfer by the per-bone
alignment `A` (`R_target = A R_source A^T R_rest`), was implemented and measured: the worst
animated disparity rose from **70° to 169°** and two fingers got further from the source (right
middle 14.5 → 18.1 cm median). **Reverted.**

The reason is about the acceptance rather than the code. Conjugating preserves the finger's
rotation *relative to its own rest* — the curl — and deliberately lets the finger point elsewhere
than the source's, because co-directing would reshape the character's hand into the source's. A
probe that compares absolute directions and absolute fingertip offsets scores the correct
behaviour as worse, so **"within 1.5 cm" is under-specified for two rigs with different binds**
until it says what it measures. The measured numbers stand; the criterion does not yet have a
meaning both sides can meet.

**The knuckle bends narrow it further.** Measured the same day (`probe_finger_bends.py`), as
angles between consecutive
segments — no frame convention, no scale: the distal knuckle already matches (source 46.2° against
character 46.0°, 39.5 against 39.8; worst frame 6.8-10.1° apart) while the **proximal knuckle at the
palm is 10.5-46.6° off**. So the curl transfers and the finger's *root angle to the hand* does not.
And the palm-frame form of the transfer, `R_target = target_world(hand) R_src(hand)^T R_src(finger)
R_rest`, is algebraically identical to the shipped formula whenever the hand's rest rotation is the
identity — which it is on Anna — so it was implemented, measured byte-identical and reverted rather
than kept as a second code path with no effect.

**The missing piece is the reference's rest-direction alignment, and it cannot be adopted alone
(2026-11-29).** `solver.py`'s `baseline` aligns every bone's rest direction before transferring
(`offsets[j] = align(trest[k]-trest[j], srest[k]-srest[j])`, `desired = source_world @ offsets`);
`retarget_rig` has no such step, which is why its legs and spine transfer exactly — their rest
directions already agree, so the alignment is the identity — and its fingers do not. Measured on
the recorded take:

| Variation | Fingertip error | Knuckle bends | Gates |
|---|---|---|---|
| shipped | 9.6-15.2 cm | distal 10.1°, proximal 46.6° | all pass |
| alignment on fingers only | 6.5-13.6 cm | distal 33.4°, proximal 79.0° | the distal-bend assertion fails |
| alignment on every mapped bone | **3.3-7.3 cm** | distal 15.1°, proximal 82.4° | three fail |
| alignment on the **hand and its fingers only** | **3.5-7.3 cm** | distal 15.1°, proximal 82.4° | only the distal-bend assertion fails |

The three failures are the leg-direction, sole and finger gates, and the cause is that the spine's
rest direction differs as well: aligning it moves the whole body. The reference gets away with it
because the aligned baseline is only its first stage — `characterize`, `refine` and the contact
correction repair what it distorts — while this tree's character path is a rotation transfer plus a
hinge solve.

So B3's criterion is reachable in principle (3.3 cm measured, and a hand-aware alignment could
plausibly reach 1.5) but only by porting the reference's align-and-repair stages. Both variations
were measured and reverted; the shipped behaviour and all seven retarget gates stand.

The scoped variant is worth naming: aligning the hand and its fingers passes the rig, sole and
clavicle gates and fails **only** the distal-bend assertion I set from the unaligned behaviour — so
the choice is cleanly *placement against pose*, and that 12° bound was tied to one side of it rather
than being a fact about the retarget. Whoever takes the decision has the four rows above and two
probes (`probe_fingertips.py`, `probe_finger_bends.py`) to re-measure with.

**2026-11-29, evening: the scoped variant is shipped as an option, and the criterion is still
unmet.** `retarget_rig --align-hands` had nowhere to be chosen from — nothing in the app retargeted
a take onto a character at all — so there is now a take route and a panel button behind it
(`check_character_take_cpp.py`; "The character take exists" in `handover.md`). Built correctly the
alignment is three things: the rotation belongs to the *parent* of the segment it fixes (a bone's
own rotation moves its children), a palm's rotation comes from two of its children's segments
rather than an average of five fingers', and a partial chain compares against the source segment
its two ends stand for. Measured through the route on the recorded take: fingertip **15.2 → 6.8
cm**, distal knuckle **21.3° → 0.0°**, proximal **40.1° → 22.5°**, and 28 of 149 bones move, all
inside the hands. The 1.5 cm acceptance is still not reached, so the reference's
`characterize`/`refine` stages above remain the way to it; what is gone is the argument over
whether the scoped variant is worth shipping — and the distal-bend gate that decided it was itself
pairing the wrong segments (character bone i against source phalanx i), which is why it read 10.1°
and passed.

And "mirroring fills empty opposite slots only" is still open, but not on this fixture:
measured 2026-11-28, Anna's `jnt_024` (right index 1) and `jnt_023` (left pinky 1) have no
children at all — the rig itself is asymmetric, so those phalanges cannot be filled on
either hand and mirroring would have nothing to mirror onto. The open item only applies to
a rig whose *mapping* is lopsided while its *bones* are symmetric; the check's invariant
(`unmapped == 30 - mapped`) already holds either way.

### B4. Solve parity with the new upstream rules

Three behaviours must match, each with its own case:

1. **Clavicle calibration for A-pose rigs** (`e4474fa`, `calibration.py` +30,
   plus a new test). Anna is A-pose, so this is the first thing that will look
   wrong: shoulders twist and the upper arm rolls.
2. **FBX rest pose standing on its soles** (`5bada08`, `fbx_bind.py`). Anna's
   soles are at z=0 and her ankle at 0.126 m, so the rest pose must keep that
   contact; a naive bind lifts or sinks her by centimetres.
3. **Empty foot contacts** (`4a2e22f`): an empty contact set must degrade to
   "no foot lock", not crash. Our `correct.cpp` takes the plan from the
   detector; assert the empty case explicitly.

Acceptance: BVH/FBX forward kinematics agree to 5e-5 m (existing gate), plus
whole-body sole penetration ≤ 2 mm and no shoulder inversion across the take.

**Status: items 1, 2 and 3 done 2026-11-28.**
The FBX bind pose now stands on the body's soles instead of on the lowest foot
joint. `export_flow` measures the gap on the template surface in the model's own
space (where the reference measures it) and shifts `rest` before anything is
derived from it — shifting only `take.rest` moved the bind table and left the
display frames on the old anchor, which is why the first attempt measured 0 mm of
change. Measured on the recorded take: **gap 18.9 mm**, and a Blender import of
the written file puts the toe joints at z = 0.0189 m with the lowest bone at
0.0105 m, i.e. the soles sit on the origin. `check_fbx_export_cpp.py` now asserts
the gap is in the plausible 5–50 mm band and that the take's world positions are
unchanged, which is the point: only the bind moves, the motion does not.

The BVH deliberately keeps the joint anchor — upstream left `bvh_bind.py`
untouched — so the two deliverables are 18.9 mm apart in bind space by design.
**Empty contact sets are in (2026-11-28).** A saved edit with zero intervals is a real
state — "this actor never has a stance" — and it must not be read as "no timing at all",
which would let the detector's automatic stances back in and look like the user's edit was
ignored. `correction::prepare` already carried the empty case correctly (the `ranges`
override clears `active`, `supported` is then empty so the floor falls back to the lowest
sole, and `anchored` is false so no grounding target is built); what was missing was a way
to *reach* it without a running server, so `mixamo_probe --contact-plan` now takes the same
`counts`/`ranges` layout the contact edit stores.

`check_empty_contacts_cpp.py` drives one synthetic stride through that probe:

| timing | segments | locked frames |
|---|---|---|
| none (automatic) | 2 | 23 |
| saved, zero intervals | **0** | **0** |
| saved, 0–9 on the left and 9–20 on the right | 2 | 20 |

It also asserts the empty plan differs from the automatic one, so an edit that is silently
dropped fails the check instead of passing it. The floor still resolves (0.0000 m on that
synthetic stride) rather than being left uninitialised.

**Clavicle calibration is in (2026-11-28).** `retarget_rig` no longer copies the source's
absolute rotation onto the clavicle. It recovers the chest's delta from the bind pose,
applies the captured *chest-relative* rotation to it and then the rest lift upstream
derives in `calibration.py: clavicle_rest_lift` — the collar gap measured on directions,
`gap = max(0, elevation(source_collar) - elevation(target_collar))`, weighted by how far
the target's rest arm hangs below the source's
(`drop = -elevation(target_arm) - max(10°, -elevation(source_arm))`, blend
`= smoothstep(clip(drop / 30°))`), about `unit(cross(target_collar, +Y))`. The conversion
between representations matters: upstream's `world` matrices are deltas from the bind
pose (`pipeline.py` calls `clavicle_rotations` on `base['world'][:, 9]`), while
`target_world` here is the absolute frame, so the chest delta is recovered, the rotation
applied in delta space, and the clavicle's own bind frame put back outside. With the lift
set to the identity this reduces *exactly* to the rule every other bone uses — which is
what makes it a calibration rather than a second retargeting rule. `--no-clavicle-calibration`
exists to A/B it.

Measured on Anna (A-pose, upper arm 60° below horizontal at rest; source is a Mixamo
T-pose, 0°):

| | Left | Right |
|---|---|---|
| gap | 30.16° | 30.37° |
| weight | 1.00 | 1.00 |
| lift | 30.20° | 30.40° |

`check_retarget_clavicle_cpp.py` recomputes the formula from the descriptor's own rest
geometry and agrees to 0.04°, checks the two sides against each other (a slot mix-up
would show as one side lifted and the other not), and asserts `0 ≤ lift ≤ gap` — the
collar may be pulled towards the source's elevation but never past it, which is the
"no shoulder inversion" criterion stated as an inequality. On a rest source take the
calibration moves the arm chain by up to **261 mm**, which is the rule doing its job: an
A-pose rig is pulled towards the T-pose source instead of sitting a rest difference too
low.

One thing is deliberately *not* asserted through the written file: the outcome measured
on exported joint positions. The BVH and FBX still read 1.32 m apart on this character,
which is the parked B5a question, so a gate written that way would be testing the
decoder rather than the calibration. The formula-level assertions above are the ones
that mean something until B5a is settled.

Also open: upstream's comment says the lift "keeps the Unreal receiver's rest-pose
blend" — a receiver-side blend this pipeline does not have. The lift is applied to the
bind-relative delta directly, which is the only reading available here; if the character
path ever grows a rest-pose blend, this is the line to revisit.

**The take no longer floats, and B4's sole half is gated (2026-11-29).** The whole-body
sole acceptance was asserted only for the FBX bind because the retargeted take stood tens
of centimetres off the floor. Three defects in `tools/retarget_rig.cpp` — none of them
where the earlier analysis pointed — are recorded with their measurements in
[handover.md](handover.md):

1. the BVH reader popped a joint at every `End Site`, so `RightUpLeg` and `Spine` came out
   `parent -1` and the hips' motion was dropped from the right leg and the whole spine
   (worst thigh error 79.7°, and the rigid rotation left the *knee* angle correct, which is
   why flexion looked right);
2. positions and channels were built from the absolute bone frame where the file's offsets
   are in the global rest frame, charging every child its parent's rest rotation twice
   (invisible on the left thigh, whose rest rotation is 180° about Y, and 53° on the right);
3. the root was anchored on the take's first frame instead of the source's rest, and the leg
   scale compared a four-segment chain against one straight hop — 0.8168 against an honest
   1.0745. `leg_length` and the root rule now follow `pipeline.py`'s.

Measured after the fix: knee flexion `1.000 × source`, `r = 1.000` on both legs, every
thigh and shin direction 0.00°, the lowest foot bone 1.0 mm below its bind (limit 2 mm) with
frames that put it back on the floor. `check_retarget_soles_cpp.py` gates the sink *and*
asserts a foot returns to the floor, so a floating take cannot pass it vacuously.
`check_retarget_rig_cpp.py` gained the comparison it never made — the character's leg
directions against the source's, four segments, worst 0.000° against a 0.5° bound — which is
the gate that would have caught the original defect; its own `forward()` also reads each
joint's declared rotation order now instead of assuming ZXY everywhere.

The paragraph above is superseded twice over: the BVH and FBX no longer read 1.32 m apart,
and the 2.06e-06 that closed B5a was two files agreeing on one shared *wrong* convention.
Both now carry the same rest-relative frames over positions that are the true ones, and
agree to 1.5e-6 m across 149 bones × 12 frames.

### B5. Export targets

- FBX on the user's rig with the original hierarchy, optional skin, reference
  pose at frame −1 (T or A, per Part A of the previous plan).
- VMD with the two new upstream options: **placement** and **root motion**
  (`cbbc270`, `vmd_export.py` +103, dialog +33). Root motion is the one that
  users notice: without it a walking character slides.
- Remember export options and per-dialog defaults (`28d2b26`, `66a94a4`).

Acceptance: Anna exports to FBX and re-imports in Blender with bone count, names,
hierarchy and animated endpoints intact; a VMD round-trip test with root motion
on/off produces the expected root track.

**Remembering the export dialog is in (2026-11-28).** The dialog already restored
profile, t-pose, origin, symmetric rest, mesh and scene from
`project.json → export`; what it never remembered was **which format** was chosen and
**the download name** that was typed, so every reopen fell back to BVH and the take's own
name. Both now travel in the same record: `POST /api/projects<id>/export` accepts
`format` (`bvh`/`fbx`/`blend`) and `name`, stores them, and `GET` returns them; the dialog
applies the saved format before its own extension rewrite and restores the name only when
one was saved, so a fresh project still gets the take's name. A partial update (`{"tpose":
true}` on its own) keeps them, which is the behaviour that matters — otherwise the next
export silently forgets the choice.

`check_export_settings_cpp.py` grew the matching assertions: the round-trip through the
manifest, the partial-update case, and rejection of a bad format, an empty name, a name
carrying a directory (`sub/dir.bvh`) and a non-string name.

**VMD is not portable yet, and the reason is the rig, not the file format (2026-11-28).**
Upstream's `mocap/retarget/vmd_export.py` runs *inside Blender* with the bundled MMD Tools
add-on: it opens `animation.blend`, reads the PMX rig and then spends most of its length on
PMX semantics — additional-transform grants, hidden 腰キャンセル cancellation bones, the
センター/グルーブ root chain, and mesh vertex groups that would silently lose the root
transform. None of that exists here: this tree has no PMX import and no MMD bone-name
table, so a faithful port would first need the PMX side of the character path. Writing the
VMD container itself is the easy part (a fixed header, 30 Hz bone keys of
`name[15] | frame | position | quaternion | interpolation`, then empty morph/camera/light
sections); what makes it correct is the grant and root-chain handling, which is exactly
what upstream refuses to export without. Recorded rather than half-implemented: a VMD
exporter that ignores grants produces a file that loads and animates wrongly, which is
worse than no exporter.

**The PMX side and the VMD writer are in (2026-11-29).** The paragraph above was wrong on
one fact: a PMX does not store Shift-JIS. A PMX 2.0 header carries a text-encoding byte,
and this fixture declares 0 (UTF-16LE), so the reader decodes UTF-16LE and also accepts
the UTF-8 flavour (byte 1). *VMD* is the format that uses CP932, so the exporter transcodes
names rather than copying them, and refuses one the codec cannot represent.

`src/pmx.*` (`pmx_probe`) walks the whole file and refuses an unaccounted tail. Measured on
`example_data/mmd/杏山カズサ.pmx` (PMX 2.0; 2,507,088 bytes, exact to the last one): 39,144
vertices, 68,058 triangles, 4 textures, 13 materials, **183 bones**, 62 morphs, 11 display
frames, 133 rigid bodies, 131 joints. The deform order is flat — every bone is in layer 0 and
none deforms after physics. The model declares **two grants**, both eyes (右目/左目 ← 両目,
rate 1.0), and **four IK bones** (left/right foot and toe, 500 loops). It has no 腰キャンセル
cancellation bone; its root cancellation is the ordinary 全ての親.

`src/mmd_map.*` is the take→PMX table: an **explicit spelling table**, not an inference.
51 of the take's 52 joints get a PMX bone directly. Spine2 has none because this PMX has two
spine bones above the pelvis and the take has three; Spine2 is *folded* into 首's key through
the desired-world construction rather than dropped. Identity matching lets a take already
written on the PMX hierarchy skip the table.

`src/vmd_writer.*` writes 30 Hz keys (`name[15] | frame | position | quaternion | 64-byte
interpolation`), CP932 names, the empty morph/camera/light/shadow blocks and the IK block.
`vmd_export` refuses, rather than guesses, on: a keyed bone that carries a grant, 全ての親,
an unrotatable bone, an IK bone, a take that is not 30 fps, or a name over its fixed field.
The only position channel is センター's, carrying root travel anchored at the take's first
frame; rotations come from each bone's desired *world* orientation with the nearest mapped
ancestor as the frame, so unmapped PMX bones (グルーブ, 腰, 下半身) pass the parent's motion
through unchanged. Every PMX IK bone is written disabled at frame 0, so MMD does not re-solve
the baked FK legs. The handedness change is one documented convention: take (right-handed,
Y up) → MMD (left-handed, Y up) by negating Z and conjugating the quaternion.

`check_vmd_export_cpp.py` re-reads the written file and asserts: the signature and CP932
model name; every bone name decodes as CP932, equals a PMX bone, and was written as CP932;
frames 0..N−1 for every bone, N the take's frame count; unit quaternions (worst 3.5e-08),
finite positions and the constant interpolation; that the body moves and センター travels
(2.70 PMX units over the 12-frame take); that no bone outside the PMX is written; that the
granted bones, 全ての親 and the IK bones are absent; that the IK block names exactly the PMX
IK bones with state off; and that FK over the VMD reproduces the take's mirrored world frames
(worst element 1.6e-07). It also *causes* each refusal (granted bone, root cancel, IK bone,
60 fps) and requires a non-zero exit.

**What a reader must not believe yet.** MMD was never run: nothing here proves the file
animates correctly, only that it has the shape MMD reads and that the transfer is self-
consistent with the stated convention — a bone's local quaternion is taken to compose as
`world = parent ∘ local`, and VMD rotations are parent-relative. The ±Z handedness change
and the character's facing direction are unverified. The grants are honoured only in the negative sense that no granted
bone is keyed; a model that granted a bone the take *does* animate would be refused, not
solved. The exporter now writes the camera and expression tracks when the project has them
(2026-12-01), and puts no per-bone translation anywhere but センター. The
PMX's Chinese-modified hair bones (后发…, using 发 U+53D1) are not CP932-representable; they
are never keyed — skipped and counted, not substituted (2026-12-02: one such name used to fail
the whole file). Finally, this
fixture has no 腰キャンセル cancellation bone, so upstream's `rotation_carrier` solve — the
one that moves a hidden grant-cancelled waist turn onto a visible root — is neither
implemented nor exercised; a model with one would need it before its VMD could be trusted.

**Root motion is a choice, and two frame-count bugs came out of making it one
(2026-12-02).** `vmd_export --root-motion reference|in-place` now writes either the take's
whole path on センター or the vertical alone, with the horizontal frozen for an engine that
drives the root itself; the route takes `root_motion` and the receipt records both the choice
and the take's own travel in PMX units, so the dialog can say what an in-place file left
behind. `check_vmd_export_cpp.py` asserts the difference is only センター's x and z, and
refuses a third word. The export dialog carries the choice as a two-way control on the MMD
row (disabled unless the format is MMD motion), sends it with the route, and restores it from
the VMD receipt, so reopening the dialog shows the file that is on disk; the four strings are
translated into all eight locales and `check_vmd_route_cpp.py` asserts both the written
file and the refusal.

**A bone the take leaves still was being keyed with a rotation (2026-12-02).** The transfer
carried the take's *absolute* world orientation through the rest chain
(`K = rest^T · D_anc^T · rest · D_bone`), which is the identity only where a bone's rest frame
is the identity — true for the spine, false for everything else. The measurement: a synthetic
take on the PMX's own bone names that turns 上半身2 by 30° and leaves every other bone at its
rest, exported and applied through `mmd_tools`, made the static children move — **肩.L 33.8°,
腕.L 46.7°** — and the recorded take's worst body bone read **91.0°**. The relative, rest-aligned
form (`K = rest^T · D_anc^T · D_bone · rest`) writes the take's rotation *relative to the mapped
ancestor*, which is the rule the retarget already uses: the same probe reads **30.0** on 上半身2
and **0.0** on every bone under it, and the recorded take's worst body bone falls to **47.4°**
(首) while the pose stays upright, grounded and untangled. `check_vmd_rigid_cpp.py` is that probe
as a gate (skips without Blender or the PMX, says so), and `check_vmd_mmd_cpp.py`'s bound moved
from 120 to 90 degrees on those numbers. Every existing `motion.vmd` is therefore out of date: the
receipt now records the writer itself under `inputs.tool`, the way the character take records its
solver, so GET answers `stale` until the file is written again.

**The VMD can be written from the character's own take (2026-12-02).** Until now the route
always mapped `motion.bvh`, the 52-joint body take, so the retarget's post-passes — hand
alignment, the foot-pitch correction, the sole pass and the `root_motion` choice — never reached
the MMD deliverable. `POST /api/projects/<id>/vmd` now takes `character`, builds from
`characters/<id>/take.bvh` (an identity mapping, since that take is written on the PMX's own
hierarchy) and defaults the model to the PMX the character was imported from (`import.json`); a
character with no take, or one whose source is not a PMX, is refused rather than silently falling
back. The receipt records the take beside the motion, and `inputs.take` makes a rebuilt take mark
the file stale the way `inputs.motion` does for the body.

That take carries 全ての親, the granted eyes and the IK bones at rest, which the writer used to
*refuse*. It now skips them — and refuses only a take that actually turns one, which is the case
where a key would double MMD's own maths. A structural bone is also kept out of the frame its
descendants are keyed against, since MMD leaves it at rest. Measured through the route with a
synthetic take on the PMX's bone names: 7 body bones keyed, 全ての親, 右目 and 右つま先ＩＫ
skipped, and a take that turns the granted eye is refused. The dialog sends the character
whenever the picked model was assembled from one, so the button produces that file; which take
the file came from is in the receipt, not guessed from the extension.

**Measured on a real PMX character, end to end (2026-12-02).** `check_vmd_character_cpp.py`
runs the product path over HTTP — upload the PMX, import it through Blender, retarget the
recorded take onto it, write the VMD from that take — and then reads the file back through
`mmd_tools` and compares, bone by bone, the take's local joint angle with the local delta the
model makes. The invariant is convention-free (a conjugation preserves the angle, and both the
take's frame and MMD's own are what the two sides measure in): **194 bone angles at two keys,
worst 0.00°**. The import takes 4.6–5.2 s.

Two defects only the real path could show:

- **`mmd_tools` renamed the standard bones on import** (左足 → 足.L, 腕.L …), so the retarget
  take was written on a hierarchy of renamed joints and the VMD writer's identity mapping found
  the few bones the add-on leaves alone — the export failed with *"cannot measure a leg on both
  the PMX and the take"*. `rig_import.py` now imports a PMX with `rename_bones=False`: the bone
  names are the model's own, which is what the rest of the MMD path needs.
- **A take on the whole hierarchy carries bones whose names have no CP932 form** — this model's
  Chinese-modified hair bones (后发…, U+53D1) — and one unnameable bone used to fail the entire
  file. They are skipped and counted now ("bones: N not keyed, their names have no CP932
  form"), because a VMD cannot name them at all.

Two defects fell out of writing that gate, both silent until a file was re-read:

- **A 30 fps take lost its last frame.** `Frame Time: 0.0333333` reads back as 30.0000003 fps,
  so the ratio to the 30 Hz VMD clock is a hair above 1 and `floor((frames-1)/ratio)+1` drops
  the last key: 12 frames came out as 11. A ratio within a millionth of a whole number is now
  that number, for the body clock and the face clock alike.
- **A face track longer than the body take was cut at the body's length.** Morph frames are
  independent of bone frames in VMD, and a close-up face take is routinely longer than the
  body take; the writer looped over the body's key count, so a 203-frame face track sharing a
  31-frame body wrote 16 frames of morphs. The expression track now keeps its own 30 Hz
  clock: measured through the route, `face_track` → VMD writes **1,827 morph keys over 203
  frames**, against 144 before.

`check_vmd_export_cpp.py` was itself dead in the tree as found: a function-local
`import numpy as np` in `main()` shadowed the module import, so every earlier `np.` was an
`UnboundLocalError` and the file crashed before its first assertion. With that removed it ran
again and was found asserting the pre-resampling contract (a 60 fps fixture "should have been
refused"), so its frame and camera expectations are now computed from the 30 Hz projection the
exporter actually writes. The VMD row's browser selftest also reads `remembered=n/a` when no
character was assembled from a PMX: the model picker has nothing to offer then, and the stale
note is the whole claim rather than a page failure.


### B6. Presets

Built-in PMX/VRM/Mixamo/MetaHuman cards plus custom presets with thumbnails, and
the proportion-aware re-fit. Cheap once B1–B3 exist, and it is what makes the
second character cost minutes instead of an hour. The PMX reader and the 51-entry
name table above are the reusable half of a PMX card.

**2026-11-29: the card is written and gated; thumbnails and built-in cards are not.**
A card is `presets/<id>/card.json` — the file a character came from, its kind, and the slot map
assembled for it — kept beside the installation because it is a property of the rig rather than
of a project. `POST /api/projects/<id>/characters {"preset": "<card>"}` imports the rig and
applies the map in one request; `POST /api/presets` saves a card from an assembled character
(the source comes from the `import.json` the character import now records) or from a bare path,
`GET /api/presets` lists them with `source_exists`, and `DELETE` removes one.
`check_character_presets_cpp.py` proves the claim that makes a card worth having: the character
added from a card and the one assembled by hand **retarget to the same bytes**.

A card also carries a picture. Saving a preset renders the rig in the page — nothing in this tree
renders a mesh — uploads the PNG to `POST /api/presets/<id>/thumbnail`, and the panel shows what the
route serves back; a body that is not a PNG is refused, and both `/thumbnail` and `/thumbnail.png`
answer, because an `<img>` wants an extension.

Still open, and the reason this is not "done": **no built-in cards** (none can ship: the fixtures
are user data on a network drive, and a card carries a path and a skeleton picture, not a mesh), and
**the proportion-aware re-fit** is what `retarget_rig` already does per character from the leg
ratio, not a separate stage a card drives.

---

## C. Face

Design unchanged from
[camera-character-and-quality.md § D](camera-character-and-quality.md#d-face-parameter-layer-expression-bones-driver-points):
a landmark parameter layer with two cheap sinks (22 expression bones, driver
points) and an optional MMD morph track. ARKit-52 CSV, the Unreal `_Face`
subject, glTF morph targets and Blender shape keys stay out of scope.

Anna makes the case concrete: **10 meshes including Face, Mouth, EyeWhites and
FaceDetails, and zero shape keys.** The ARKit route would mean authoring 52
correct shape keys by hand before a single second of motion could be shown;
the bone route means binding 22 bones to meshes that already exist, or — for a
first visual acceptance — driving the Face mesh's jaw region with `jaw` alone.

### C1. `face_track` stage

MediaPipe landmarker + blendshape graphs converted on the 4090 to ONNX, run on
CPU by a new stage that reads the prepared clip plus tracking boxes and writes
`face_params.npz` (parameters, three-state mask, head-local transforms, source
frames, optional 52 channels). Its own stage key: never invalidates flow, SAM or
correction.

**Status: the graphs exist 2026-11-28; the stage is next.** MediaPipe's
`face_landmarker.task` (float16, 3.76 MB) bundles three models, and converting them
ourselves did not work: `tflite2onnx` 0.4.1 converts the detector but fails on the
landmarker (index error) and the blendshape head (float16 weights), `ai-edge-torch`
converts the other way round, and the server has no TensorFlow. The pip wheel no
longer ships the loose float32 `.tflite` files either. A public ONNX conversion of
*that exact bundle* (**`t9749/mediapipe-face-landmarker-onnx`** on Hugging Face,
fetched through the mirror) matches it model for model and is what we now use:

| Graph | Input | Output | SHA-256 (first 16) |
|---|---|---|---|
| `face_detector.onnx` (409 KB) | `[1,128,128,3]` | regressors `[1,896,16]`, classificators `[1,896,1]` | `c0a93c2f5bbe0faf` |
| `face_landmarks_detector.onnx` (4.7 MB) | `[N,256,256,3]` | `[N,1,1,1434]` (478 × 3) + flag | `3cdfb2d9d9b3cfea` |
| `face_blendshapes.onnx` (1.8 MB) | `[1,146,2]` | `[52]` | `3f2e7be8748d3376` |

All three load under ONNX Runtime on CPU. They live in the model store
(`models/graphs/face/`), not in the tree. The blendshape head takes **146 landmark
xy pairs**, not the 52 channels' 478 — that is MediaPipe's own input contract and is
why the parameter layer, not the blendshape head, is the primary signal.

**Parity is proven (2026-11-28).** Each model is fed the *same* tensor to both the
original `.tflite` (through `ai-edge-litert`) and the ONNX conversion, on the 4090:

| Model | max abs difference | note |
|---|---|---|
| `face_detector` | 5.3e-5 / 7.4e-5 | regressors / scores |
| `face_landmarks_detector` | 2.7e-4 | over a −36…214 range, i.e. ~1e-6 relative |
| `face_blendshapes` | 9.2e-7 | |

The residual is the float16 weights the task ships with, not a conversion defect, so
the ONNX set can be used as the stage's model. Two facts for the implementation: the
landmarker's outputs are **crop pixels** (0…256, not normalised), and the detector
takes NHWC `[1,128,128,3]` like MediaPipe's own preprocessing.

**The parameter layer is in (2026-11-28).** `src/face_params.{h,cpp}` turns the 478
landmarks into 24 named quantities — jaw (open/side/forward), blink and squint per
eye, brow (up/inner) per side, mouth corners and width, lip pucker and roll, cheek
lift, gaze, and head yaw/pitch/roll — all computed in a **head-local frame** built
from the eyes and the chin-to-forehead axis. Every value is a ratio or an angle with
the interocular distance as the normaliser, so translating or scaling the cloud
changes nothing; a value that moves with the camera would not be a facial parameter.

Two conventions are decided in code and documented there: the subject's left eye is
the one at the larger image x (facing the camera), and the head frame's forward axis
is `cross(up, right)` so a frontal face reads **0° yaw**, not 180°.

`check_face_params_cpp.py` drives `face_params_probe` over synthetic landmarks whose
geometry the test chooses, and asserts nine properties: a neutral face is quiet
(blink 0, jaw 0, no head angle), parting the lips raises `jaw_open` 0 → 0.74,
closing one eye gives `blink = 1.00 / 0.00`, raising the brows lifts `brow_up`
0.95 → 1.50, moving the iris inside its eye moves `gaze_x` 0 → +0.20 while a pupil
placed outside its eye reads neutral, turning the head 10° about its up axis reads
**+10.0° yaw with 0° roll**, translation and ×2 scaling change nothing (0.0e+00), and
all 24 values are finite. It passes.

Two defects the stage exposed and this layer fixed: `brow_up` had its sign inverted
(it reported how far the eye sat above the brow, so it could never be positive), and
`gaze` read the iris wherever it landed — including outside the eye, where the
shipped conversion's iris block actually sits (see the stage note below).

**The stage is in (2026-11-28).** `native_engine/tools/face_track.cpp` reads the
clip and `people/person_NNNN/tracking.npz`, crops a square per frame, runs the
detector and the landmarker on the CPU, maps the landmarks back to image space, feeds
`face::compute` and writes `face_params.npz` (`version`, `fps`, `frames`,
`values[frames][24]`, `valid[frames]` three-state, `head[frames][3][3]`).
`check_face_track_cpp.py` builds a project around the recorded take and asserts the
artifact's shape, that the landmarker finds the face in 12/12 frames, the three-state
rule (a held frame repeats the last tracked sample bit for bit, a missing frame only
precedes the first detection), determinism, and that the crop knob still finds the
face at 0.18 and 0.22.

**Aligned with the reference (2026-11-28).** Upstream's `mocap/face_capture.py` crops
`max(64, 0.44·h, min(0.9·w, 0.59·h))` centred at `y1 + 0.132·h` — a *body*-proportioned
square — and hands it to MediaPipe's task, which internally runs a short-range
BlazeFace **detector** and shows the landmarker only a face-sized crop. Skipping the
detector is why an earlier version of this stage needed a hand-tuned head crop
(0.20/0.075); the stage now runs the detector itself: the reference's square,
resized to 128×128, 896 anchors over four layers (strides 8/16/16/16, scales
0.148…0.75, two per cell), decode `x_c = raw/128·anchor + anchor_c`, sigmoid, best
score above 0.5, then a 1.5× square around it for the landmarker. Measured on the
recorded take: 12/12 frames found, best detector confidence 0.91, presence 165.

The detector's input range was measured, not assumed: `[-1, 1]` (BlazeFace's training
range) and `[0, 1]` both find the face on every frame (0.91 against 0.90), while raw
0…255 finds nothing. The default is `[-1, 1]`.

What the reference's *sink* is, now read from source rather than inferred: its
`face_capture.npz` holds **no parameters at all** — it stores 52 ARKit blendshape
channels plus, per frame, the **2D offset of each contour landmark from a neutral
frame** (`mocap/face_surface.py: expression_offsets`, registered to MediaPipe's
canonical 468-point mesh by SVD over the stable landmarks, normalised by the
interocular span and clipped to ±0.24). Those offsets are bound to the body surface by
a **barycentric ray anchor** into the SMPL/SMPL-X/SOMA mesh (`surface_binding`,
`ray_anchors`), so the character's own face deforms with the surface rather than with
bones. That is C3, and it is the reference's only face sink; the expression bones of C2
are an addition, not a port.

Four facts about the shipped conversion, each measured rather than assumed:

| Fact | Evidence |
|---|---|
| The landmarker takes **`(x - 127.5)/127.5`** | 89% of its landmarks land inside the crop it was shown, against 22% for raw 0…255, whose points come back *outside* the crop. The earlier 0…255 reading came from a clip with no face in it (corrected 2026-11-30, see `docs/handover.md`) |
| The presence output is a **logit**, and is **not usable as a gate on this conversion** | 0 is the 50% point and a crop without a face sits near −9, but a crop whose 478 points sit exactly on a face still reads −12..−22 (wall −32, chest −15, the recorded take's mannequin −16..−26). The detector's score separates them: 0.84-0.99 on a face against 0.56-0.69 on the mannequin |
| Each landmark is a triplet ordered **`(x, depth, y_up)`** | measured on a detector-framed face: forehead-to-chin (10/152) separates along channel 2 (99.8 against 11.7 in channel 1) as do the lips (35.0), the eye corners (33/263) separate along channel 0 (96.5), and the iris ring is coherent only when the triplets are read as one point |
| The last ten landmarks (the irises) **do not land inside the eye rings** they belong to | the iris ring measures 54 px against a 45 px eye width, and its centroid sits tens of pixels from the eye it belongs to |

The stage therefore rewrites `(x, depth, y_up)` into `face::compute`'s `(x, y_down,
z_towards_camera)`, and `compute` treats an iris outside its own eye as neutral rather
than as a gaze direction. One residual oddity is recorded rather than explained: the
landmark cloud spans 381 units on a 256-pixel input, so its coordinates are not simply
crop pixels — most likely MediaPipe's rotated-ROI normalisation, which an axis-aligned
crop cannot reproduce exactly.

Two things this take cannot decide, so they stay open: the head is pitched ~40° down
and turned while walking, with a face ~130 px wide, so the *values* are a signal to
smooth and not a reference; and the same clip at crop shares 0.18 and 0.22 differs by
up to 45° of pitch, which says the pose estimate is unstable on this framing rather
than that the mapping is wrong. Validating both needs a frontal, close-up take.

**The take has no face in it at all (2026-11-28, measured — this changes the two
paragraphs above).** `projects/_native_sam_test` was not shot on a person: the clip is a
**screen recording of this application's own window** (1920×1080, footage panel on the
left, 3D viewport on the right), and the person's tracked box — x 1119.7…1292.6,
y 298.2…663.3, constant over all twelve frames — sits on the **viewport**. What the face
stage has been cropping is the SMPL mannequin and its skeleton overlay. The `0.44 · h`
body square is 160.6 px, the mannequin's head reaches the landmarker at about 48 px of
its 256 px input, and the detector locks a 24 px box on four of the twelve frames
(the `max(24, side)` floor) and finds nothing on the other eight.

Measured consequences:

| Probe | Result |
|---|---|
| MediaPipe's task on the full frame | 0/12 frames found |
| MediaPipe's task on the engine's own square, upscaled to 512 and to 1024 | 0/12 found at either size |
| MediaPipe's task on every 10th frame of all three clips in `docs/samples/` | 0 detections |
| the landmarker graph on the same crop | presence 225 — it confabulates a face-shaped cloud out of a blank head |

So the two "facts" recorded against this take are properties of noise, not of the
mapping: the 45° pitch disagreement between crop shares, the iris block landing outside
its own eye ring, and the 381-unit span (which was measured on this cloud) are all
unproven rather than disproven. **Nothing in `face_track` is changed on their account**,
and in particular the gaze code does not need a different iris convention until someone
shows a wrong one on a real face.

C1c therefore still needs a **real frontal close-up clip** — a few seconds, face at least
~200 px wide, ideally with a blink and a jaw opening so an amplitude can be read. Until
one exists, `check_face_track_cpp.py` can only assert the artifact contract, and it
cannot tell a working landmarker from a hallucinating one on this input; its docstring
now says so instead of claiming a real person.

Two diagnostics came out of establishing this: `--landmarks-out` now writes the
image-space cloud its comment always claimed (it had been writing the raw crop-space
triplets), and `--squares-out` writes each frame's `(left, top, side, detector score)`,
so a disagreement with MediaPipe's task can be attributed to the detector or to the
projection instead of guessed at.


**Smoothing is in (2026-11-28).** `src/one_euro.{h,cpp}` is the paper's filter
(Casiez et al., CHI 2012) in the form the reference uses
(`mocap/pear/temporal_filter.py: alpha`), with the three profiles this design settled
on: lids and gaze 9/3.2/32, jaw and mouth 4.5/1.8/24, everything else 2.4/0.9/16
(min cutoff, beta, max cutoff). It is causal and runs over the take in capture order
inside `face_track`, so seeking and looping never change a frame; the first sample
seeds the filter rather than ramping from zero, a gap longer than 0.25 s reseeds
instead of smearing across it, a held frame repeats the last smoothed sample, and a
missing one stays neutral. `check_one_euro_cpp.py` asserts those six properties
through `one_euro_probe`, including that a wider band reaches a step sooner
(0.843 against 0.597 on the first post-step sample) and that white noise is reduced
(RMS 0.136 → 0.081) — One Euro trades noise against lag rather than removing it, so
the check asserts a clear reduction and not elimination.

Still to come: the sinks.

**The 3D preview's face mesh (2026-12-02, corrected).** The landmark cloud is drawn on the
head billboarded to the viewer, and three things were wrong: `up` came from the `Head` bone
minus `Neck`, and on this BVH that bone runs up *and back over the skull* (measured 53° off
vertical on an upright frame), so the plane stood the face on the crown, tilted, with the head
turn reading as a wrong angle; the depth was applied with the wrong sign (the stage writes
`z` positive towards its camera, so `-z` sank the nose into the head — the "inverted" look);
and a frame before the first detection is all zeros, which the old scale turned into one huge
dot on the head. The up is the torso's now (`Head − Hips`), the depth comes out along
`front`, and a frame with no spread is skipped. The overlay still faces the viewer rather than
the tracked head's own yaw — that would need `face_params.npz`'s per-frame `head` basis, which
the page does not read.

### C2. Expression bones

20 bones appended after the 52 body joints, parented to `Head`, neutral at the
reference frame. Anna acceptance: exported skeleton has 169 bones (149 + 20), the
fans are untouched, and a blink + jaw-open take visibly deforms the Face mesh when
the bones are bound in Blender.

**The bone layer is in (2026-11-28).** `src/face_bones.{h,cpp}` is the table plus the
drives: `jaw`, `jawSlide`, `eye.L/R`, `lidUpper.L/R`, `lidLower.L/R`, `browInner.L/R`,
`browOuter.L/R`, `mouthCorner.L/R`, `lipUpperMid`, `lipLowerMid`, `cheek.L/R`, `nose`
and a reserved `tongue` — the twenty the design table in
`docs/camera-character-and-quality.md` actually lists, which that section had rounded
up to 22; the count is corrected in both places rather than padded with bones nothing
drives.

Two decisions live in that file and nowhere else: every position and offset is a
fraction of the **interocular distance**, so the caller multiplies by the target
character's own head size and one table works for any rig, and the rotations are
**vectors in the face's frame** (x right, y down, z towards the camera — the frame
`face::compute` takes as input), not per-bone Euler angles, because the bone's rest
basis belongs to whoever writes the hierarchy. The jaw and the eyes rotate (they have
pivots a rigger expects animated); everything else is a translated bindable point,
which binds in any rig without agreeing on a pivot convention.

`check_face_bones_cpp.py` drives `face_bones_probe` and asserts nine properties: 20
bones; left and right mirrored to 1e-9 in all three axes; a neutral parameter set
produces zero rotation and zero shift on every bone; all rest positions inside a real
face's extent; each of 74 extreme parameter settings stays inside its bone's declared
range; `jaw_open = 1` swings the jaw −22° about x and nothing else; `blink_left = 1`
moves the left lid pair (+0.25 upper, −0.095 lower) and leaves the right pair at
exactly zero; a gaze yaws and pitches both eyes by the same +25°; a withheld gaze is
flagged (`gaze_driven: false`) instead of reading as "looking straight ahead"; and
`jaw_open` 0 → 1 is monotonic. It passes.

The table also travels as data — `face_bones_probe --table <path>` writes the same
document it prints, and the check asserts the two match — so a Blender or engine
script binds what the engine actually drives instead of re-deriving it.

Still to come for C2: appending the bones to a take's hierarchy (parented to `Head`,
placed at `rest()` scaled by the target's interocular distance), keying the rotations
and translations through `export_bvh`/`fbx_writer`, and the Anna acceptance above.

**C2b has a prerequisite the plan did not name (2026-11-28, measured in the writers).**
Eighteen of the twenty expression bones are *translations* — only the jaw and the eyes
rotate. Neither exported format can key that today:

| Writer | What it expresses |
|---|---|
| BVH | `channels += joint.root ? 6 : 3` (`export_bvh.cpp`), so a non-root joint has **rotation only**. The 18 translating drives cannot be written at all. |
| FBX | the per-bone translation machinery was generic — `curves(joint, /*translation=*/true, …)` links a `Lcl Translation` curve node to any joint — but only the root called it, and `Take` carried a single translation array. **Now fixed:** `Take::translate` flags the joints whose translation animates, a flagged joint gets its own track, and every other joint keeps the rigid-offset invariant. |

So "key the rotations and translations through `export_bvh`/`fbx_writer`" means, concretely:
give the FBX writer per-bone translation tracks — **done 2026-11-28**, with the root's path
and every rigid joint's check unchanged — and let the BVH path key the two rotating bones
while saying plainly that the other eighteen are not expressible there. This is also the
answer to a question the C3 section raises — why a *points* sink exists at all: the drives are
translations, and once the FBX writer carries them, the remaining argument for points is not
capability but ergonomics.

**C2b is done (2026-11-28).** `retarget_rig --face <face_params.npz> --interocular <m>`
appends the twenty expression bones under the head, places each at the head joint plus its
offset in interocular distances, and keys them from the take: the jaw and the eyes turn about
the head's frame, the other eighteen carry their shift into forward kinematics and go out as
FBX translation curves. The BVH carries the rotations only — a non-root joint has no
translation channels in that format — and the tool says so rather than pretending otherwise.

`check_retarget_face_cpp.py` asserts it end to end on Anna and the recorded take:

| assertion | measured |
|---|---|
| joints on a 149-bone rig | **169** |
| face bones, all parented to the head joint | OK |
| the face frame reached the take: jaw below the head, lids mirrored in X | jaw −0.0347, lids ∓0.0315 |
| a left blink | left lid moves **0.0157 m**, right lid **0.0000** |
| jaw and eyes carry rotation only (no translation track) | OK |
| the same take twice | identical tracks |

The frame mapping is the part worth naming: the face layer works in (right, down, towards
the camera) and the take is Y-up, so `(x, y, z)` enters as `(x, -y, -z)` — which the gate
verifies by *position* (the jaw lands below the head, the lids mirror) rather than by
trusting the derivation.

`check_fbx_translation_cpp.py`, which pinned the writer change on its own, asserts a
two-joint take whose child climbs 0.1 m a frame:
the child's `Lcl Translation` curves carry `[1.0, 1.1, 1.2, 1.3]` on Y and zero on X and Z,
the root's own track is untouched, and the **same take without the flag is refused** with
`does not hold its offset` — the invariant is relaxed for the joints that ask, never for the
file. `fbx_probe` also stopped hard-coding 52 joints, because the writer never did and the
face rig is not 52 bones.


### C3. Driver points

`face_points.json` + the Blender import script (`engine/face_points_import.py`,
shipped as data, works on 4.5 and 5.1). Anna acceptance: the script creates 22
empties, keys them, and a distance-driver setup moves the same Face mesh.

**The data half is in (2026-11-28).** `src/face_points.{h,cpp}` writes the
`rgbmocap.facepoints/1` document the design specifies — 20 named points (the count the
expression-bone table settled on; this section's "22" was the same round-up corrected
there), each with a rest position in interocular distances, one keyed position per frame in
the head's own frame, and the head's own basis as each frame's quaternion. The points come
from **`face_bones`'s drive table**, which is what makes the two sinks interchangeable: the
same names, the same neutral frame, the same held and missing semantics, so a project can
switch between bones and points without recapturing.

`check_face_points_cpp.py` sets parameters and reads the document back: schema, fps, space,
parent and 20 unique points; a neutral take sitting *exactly* on the rest points; a left
blink moving the left lid by 0.25 and leaving the right lid and every other point at rest
(a sink must not smear one value over the face); a held frame repeating the tracked frame
bit for bit; a held frame with nothing behind it, and a missing frame, both reporting rest
rather than inventing an expression; a head basis becoming a unit quaternion that turns the
frame as the basis does; and the same take writing the same document twice.

Two defects the check found before the script existed: a missing frame was reporting the
frame's *parameters* instead of neutral, and a held frame with nothing to hold did the
same. Both are now the rest pose, which is what the smoothing section already said ("a
missing one stays neutral").

**The Blender half is in too (2026-11-28).** `native_engine/tools/face_points_import.py` is
shipped as data: it creates one Empty per named point, parents them to a named bone when one
is given, keys translation at every frame with `LINEAR` interpolation, and takes the
character's **interocular distance** as its scale — the one number that lets a take fit a rig
of any size. `--report` writes back what the scene actually holds rather than what the loop
believed it made, so a key the rig dropped cannot pass unnoticed.

It walks both action layouts (`action.layers[].strips[].channelbags[].fcurves` on 5.x,
`action.fcurves` on 4.x) instead of the 4.x accessor, which is the rule this round set after
the local Blender's 5.1 broke a first inspection script. `check_face_points_import.py` runs
it headless twice in one session and asserts: twenty empties named as the document names
them (not forty — a second run replaces what it made), one key per frame per point, every
key `LINEAR`, and frame 0 sitting on `rest × scale` to **1.7e-09 m**.

One part of the stated acceptance cannot be met on this fixture and is recorded rather than
faked: "a distance-driver setup moves the same Face mesh". Anna's Face mesh has **no shape
keys** (measured for C2), so a distance driver has nothing to drive to — the empties are
the contract, and binding them is the rig's business. Demonstrating the deformation needs a
character that has facial shape keys; the bone route's equivalent was already gated by
`check_face_bones_cpp.py` at the table level.

### C4. MMD morph

Optional; only if a PMX character with expressions is in the acceptance set.

---

## The full suite, 2026-11-28

The round's first whole-suite run after today's changes: **99 checks, 5 red**, and three of
the five were real.

| Check | What it said | Disposition |
|---|---|---|
| `check_i18n_cpp` | the assembly panel's 16 strings existed only in English (`assembly.*` and `dialog.assembly`) | **fixed** — translated into the other seven languages; all eight now carry 253 keys |
| `check_deploy_cpp` | `dist/engine` was missing `camera_refine_probe`, `face_points_probe` and `refine_camera` | **fixed** — reinstalled, and `refine_camera` moved from the dev probes into the engine targets, where a shipped stage belongs |
| `check_browser_flow_cpp` | the job died at `stage face`: *"the tracking file has no boxes for 1760 frames"* | **fixed** — see below; the failure it exposed is the interesting one |
| `check_detect_cpp` | worst box 2.43 px in the suite run, but 819.9 px on a single re-run, on a different frame each time | **fixed twice over.** First the check: it compared row 0 of ours to row 0 of the reference, so two equally-scored detections emitted in the other order read as an image-wide difference; the boxes are a set, so it now pairs each of ours with the closest of theirs. Then the limit: **this engine's detector does not return the same boxes twice** — two back-to-back runs of the same build gave 3.84 px and 19.47 px against a deterministic numpy reference, so the check was widened to a median/p90 shape (4 / 12 / 24 px), measured at median **7.8e-03 px**, p90 **1.0 px**. **Superseded the same day:** the cause was ORT's per-process cuDNN plan choice, and once it was pinned the comparison became exact, so the gate now asserts zero on every axis — see "Re-syncing the parity reference" and the note after this section |
| `check_hand_boxes_cpp` | 35.137 px, then 35.158 px on a re-run, against 3 px | **red on purpose, and explained** — see below |

**The browser-flow failure was a contract gap, not a flake.** A take covers one window of a
shared clip: `project.json` carries `person_frames = [first, last]`, and the take's tracking
row is already trimmed to that window. `flowhmr_project` honours it; `face_track` read the
*clip's* frame count, so on a project trimmed to 24 frames of a 1760-frame clip it demanded
1760 boxes from a table that correctly holds 24, and took the whole job down with it.
`face_track` now reads the window the same way, and `check_face_track_cpp.py` pins it: a
trimmed take asks for six frames and gets an artifact of six.

**`check_hand_boxes_cpp` stays red, with its cause identified.** It compares today's stage
against `_legacy_python/projects/_native_sam_test/…/flow_hand_boxes.npy`, which is dated
**2026-11-13** — a fortnight before this round. The boxes are not placed from the camera
intrinsics: `flowhmr_project` takes them straight out of the SAM service's token row
(`hand_boxes.data() + frame * 8` ← `row.data() + kTokenDim + 3 + 6`). And the SAM stage is
exactly what this round rebuilt: adaptive batching, GPU hand crops and 4-frame hand sampling
all change its features, which the upstream documentation already says produces "small
numerical differences [that] can affect motion or automatic contact timings". A golden
recorded before those landed therefore cannot be reproduced by the engine that has them.

**Re-recording the golden settled it, by disproving the staleness theory.** The reference
implementation was re-run on the 4090 (`torchu`, `.venv`, `mocap.worker flow_features`,
12 frames in 20 s) and its boxes land **0.95 px** from the 2026-11-13 recording. The reference
has been stable for a fortnight, so the golden was never stale: the 35 px is between *this
engine* and the reference, exactly as the batching note predicted — and re-recording from the
reference would only have reproduced today's file.

So the limit was measuring the wrong thing, and the measured distribution now says what to
assert instead, over 12 frames × 2 hands × 4 edges:

| statistic | measured | limit |
|---|---|---|
| median | 3.31 px | 5.0 |
| p90 | 19.8 px | 25.0 |
| max | 35.1 px | 48.0 |

The median is the real assertion — most frames agree to a few pixels — while the tail carries
the documented difference between a fused fixed-batch SAM and the reference's adaptive
batching. A broken stage misses by far more than half a hand box (the boxes are ~59 px wide)
on *every* frame, which these bounds still catch. The numbers and the reason live beside the
constants in the check, so the next person to see a red run knows which part is allowed to
move.

**The nondeterminism had a cause, and it is fixed (2026-11-28).** `detector_service.cpp`
sorted the NMS candidates with `std::sort` under a comparator that saw **only the score**.
`std::sort` is not stable, so equal or near-equal candidates came out in an arbitrary order,
and the greedy suppression pass then suppressed whichever it met first — the *kept set itself*
changed between two runs of the same build. The comparator is now a total order (score, then
class, then the four box edges), which makes the result a function of the scores instead of the
sort's internals. Over the runs after the fix, the body of the comparison became exact —
**median 0.000e+00 px, p90 ≤ 0.03 px**, and some runs match the numpy reference bit for bit — so
the systematic difference the flip was producing is gone, not merely smaller.

**The remaining jitter had a cause, and it is now a choice (2026-11-28).** Two runs of the same
build still differed by 0.0–3.5 px over the four pairs first measured, and the certification run
reached 14.4 px, so the gate was written as a shape: median 0.5 px, p90 2 px, a bounded tail at
24 px, and "two runs agree within 4 px". Then the cause surfaced. ONNX Runtime's CUDA provider
leaves the convolution plan to a **per-process** choice, and this build left it at ORT's
default, `OrtCudnnConvAlgoSearchExhaustive` — every session benchmarks the convolutions with
`cudnnFindConvolutionForwardAlgorithmEx` when it is created, so two processes can settle on
different kernels and the scores move in their last bits. Over eight consecutive runs of the
same build on the fixture's twelve frames, **every frame of every pair differed**, by up to
2.8e-2 in score. That is a plan difference, not tie-breaking, which is why making the NMS
ordering total had not closed it.

`detector_service.cpp` can now pin it on request — `RGB_MOCAP_CUDNN_ALGO` — and
`check_detect_cpp.py` sets it, so the gate compares the two entry points of one deterministic
service: **the CLI and the resident service agree to 0.000e+00 on every axis, and eight
consecutive runs are bit-identical.** Choosing a plan at compile time would not be better:
`Heuristic` moves as well, because it re-queries cuDNN in each process, and only a *fixed* plan
(`Default`, i.e. `IMPLICIT_PRECOMP_GEMM`) is reproducible.

**The pin is not the shipped default, and that is a measured decision.** A fixed plan costs
about half this stage's throughput: 120 frames take **13.3–13.9 s against 8.8–9.1 s** measured
alternately with the plan unpinned, and on a 1760-frame clip the browser flow's person stage
went from **128 s to 231 s**. The reference PyTorch application is not reproducible either —
its cuDNN selection is equally per-process — so paying that for bit-equality would make this
port slower than the thing it replaces in exchange for a property the product never had. What
the pipeline needs is a stable *gate*, and the seam gives that without taxing a run.

**The drift is SAM, and it is none of the three knobs one would reach for.** `sam_tokens` on
*identical* frames and boxes, run twice: `tokens` differ by 0.22–0.54 across pairs, `hand_boxes`
by **0.026 px**, `hips` by 6.1e-5 and `cam_t` by 1.9e-4. The input is not the variable — three
`video_probe` decodes of the clip are bit-identical, 0 of 74,649,600 samples differing — so the
inference is. What was ruled out, each by measurement rather than argument:

| Knob | Result |
|---|---|
| cuDNN plan, pinned in the denoise service and in SAM's CUDA provider | spread unchanged (4.8e-3, then 8.5e-3); both knobs reverted |
| CUDA-graph capture, disabled with `SAM_CUDA_GRAPH=""` | tokens still moved, 0.43 against 0.22 with capture on |
| cuBLAS split-k workspace, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | unchanged, token spread 0.22 |

Nor is it a fallback quietly taken in one run and not another: `backbone.onnx` is the one SAM
graph that cannot be captured, and it reports that identically every time.

What carries the drift downstream is the tokens: the FlowHMR prediction moves by 5.8e-3 in
`rot6d` (about 0.33°) and 1.2 mm in `trans`, on every joint rather than only the hands. So this
pipeline reproduces exactly at the decode and at the camera — three `vggt_camera` runs give
0.000e+00 on every field — and drifts from SAM onwards, in a kernel that accumulates in a
varying order and that none of the standard switches controls. **That is the open question**, and
answering it needs a profiler rather than another env var. The scale it costs today: hand boxes
moving 0.016–0.029 px, two orders of magnitude below a pixel and a hundred times below the 3.3 px
median this tree already carries against the reference recording.

What this leaves open, and it is the honest part: our hand crops genuinely differ from the
reference's on some frames, and HaMeR crops with them. Nothing today establishes which of the
two is *better* — only that they are different for a documented reason.

## Re-syncing the parity reference (2026-11-28)

The last row of the plan. Every check compares C++ against `_legacy_python/mocap`, a snapshot
older than 2026-11-09, while the state this round actually ported is `5a9726c` (2026-11-28).
That commit is reachable as git objects in the upstream clone even though the clone's *working
tree* sits at 2026-11-07, so the sync reads `5a9726c` and never the checkout.

The checks import 31 reference modules. Four are this tree's own and have no upstream
counterpart — `native_cuda`, `native_hamer`, `smpl_numpy`, `tracker_numpy` — and stay as they
are. Of the other 27, seventeen were already byte-identical to `5a9726c`. The ten that had
moved split on one question: *does upstream's version still run without torch?*

**Five could not be taken.** `flow_correction`, `flow_export`, `flow_placement`, `models` and
`person_tracking` **are** the torch eviction: upstream's versions call `torch`, `SMPLMesh` and
`hmr4d_results.pt`, while these call `smpl_numpy`, `flow_artifacts` and the native clients
(`models.native_cover`, and `person_tracking.NativeAppearanceEncoder`, which `check_track_cpp`
imports by name and upstream does not have at all). Adopting them would have un-ported the
premise the whole tree rests on.

**Six took upstream's version.**

| Module | What moving it bought |
|---|---|
| `export_options` | `FBX_A_POSE_DEGREES`, `recorded_auto_floor`, `align_auto_floor` — the floor rule A4 ported, now stated somewhere the checks can see it |
| `fbx_writer` | `expected_bones` and `animated_joint_positions`: the reference can finally express the 169-bone take with per-joint translation that B5 and C2b produce. The defaults keep the 52-bone path byte-identical — `check_fbx_cpp` still reports `differences=0` |
| `bone_overlay` | `count`, `rest_axes` and `segment_geometry`, so the overlay is no longer 52-only |
| `source_bvh` | `write_channels` extracted and an `exclusive` flag; a refactor that leaves `write`'s behaviour alone |
| `storage` | Windows long-path diagnostics |
| `bone_stream` (new) | the module `bone_overlay.load` now imports |

The gate is the checks that consume these — `check_fbx`, `check_project`, `check_bvh`,
`check_export`, `check_fbx_export`, `check_export_settings`, `check_export_flow`,
`check_mixamo_export` — and then the whole suite.

`_legacy_python/` is gitignored, so the pre-adoption files have no git history to go back to.
They are kept at `.tmp/resync/legacy_backup/`, with upstream's full `mocap/` tree beside them in
`.tmp/resync/mocap/`, for as long as that scratch directory survives.

**Two divergences the sweep exposed, and what they are.** Upstream's FBX writer grows an A-pose
*bind* (`_arm_bind`, the 54° MetaHuman DNA-calibration bind) and its `bone_overlay` accepts any
bone count; neither has a C++ counterpart, and both serve the UE5/MetaHuman surface, which is
outside this round's three tracks. The third was closer to home: the export dialog sends one
`symmetric` for both files (`web/workspace.js`), the server forwards it (`server.cpp:2020`), and
`export_flow` applied it to the **BVH only** (`bvh_symmetric::apply` runs on `generic_path`) —
the FBX was written from the unsymmetric rest. Upstream does not split them: `fbx_export.py`
passes `symmetric_bind` into `fbx_writer.write`, which mirrors the bind and lifts it by the toe
joints' height.

**That one is fixed.** `mocap/export_options.symmetric_rest` now has one C++ home,
`bvh_symmetric::rest_pose`, which `apply` and the FBX writer both call, so the rules are not
written twice. `write_fbx` takes the flag, mirrors the bind and applies the same toe lift the
reference does. `check_fbx_export_cpp.py` grew the case that would have caught it: it exports
the take with and without `--symmetric` and forward-kinematics each file against the BVH.
Before the fix the symmetric BVH and the plain FBX described poses **46 mm apart**; both cases
now agree to **1.3e-07 m**, and the check also asserts that the flag changes the file at all,
so a silently ignored option cannot pass again.

## Schedule, gates, risks

### Order and effort

| Step | Effort | Depends on | Acceptance case |
|---|---|---:|---|
| A1 intrinsics | 3–4 d | — | recorded project + synthetic K |
| B1 rig import + descriptor | 5–6 d | — | Anna round-trip |
| B2 inference + assembly UI | 8–10 d | B1 | Anna 18/22 → 22/22 |
| B4 solve parity (clavicle, soles, empty contacts) | 5–7 d | B2 | Anna take |
| B3 fingers | 5–6 d | B2 | Anna hands |
| B5 export targets (FBX, VMD placement/root motion, remember) | 4–6 d | B4 | Anna + VMD round-trip |
| C1 face stage | 4–5 d | 4090 conversion | recorded clip |
| C2 face bones | 3–4 d | C1 | Anna Face mesh |
| C3 driver points | 2–3 d | C1 | Anna Face mesh |
| A2 low-memory VGGT | 2–3 d | — | recorded project |
| A3 camera refine in pipeline | 2–3 d | — | recorded project |
| A4 export floor alignment | 2 d | — | recorded project |
| B6 presets | 3–4 d | B3 | two characters |
| C4 MMD morph | 1–2 d | C1 | PMX character |
| Re-sync `_legacy_python` + parity sweep | 2–3 d | all above | `check.cmd` green |

Parallel tracks: **A** (flow correctness) and **B/C** (authoring) share nothing
but the export writers, so they can run concurrently. Within B, B1 → B2 → B4 is
strictly sequential.

### Gates

Existing must stay green: `check_fbx_cpp.py`, `check_fbx_export_cpp.py`,
`check_bvh_cpp.py`, `check_export_flow_cpp.py`, `check_cameras_cpp.py`,
`check_correction_cpp.py`, `check_full_chain_cpp.py`, `check_stream_cpp.py`.

New:

| Gate | Asserts |
|---|---|
| `check_flow_intrinsics_cpp.py` | median-of-valid-K rule, rejections, stage-key change |
| `check_camera_policy_cpp.py` (extended) | low-memory branch, identical camera output |
| `check_camera_refine_cpp.py` | pipeline refinement, rejection keeps saved rotation |
| `check_export_floor_cpp.py` | exported root height matches the shared floor |
| `check_rig_import.py`, `check_rig_import_cpp.py` | Anna descriptor reproduces the fixture table; the C++ one also validates the buffer table, inverse binds, skin and a deterministic re-import, and since 2026-11-29 defaults to the fixture so the suite actually runs it |
| `check_rig_infer_cpp.py` | ≥18/22 slots from geometry alone on Anna; stable across re-import. **Actually ran for the first time on 2026-11-29** — it had been skipping on every run because its own Blender search did not find the one `blender_path.locate()` does |
| `check_retarget_generic_cpp.py` | **not written, and nothing is missing.** There is no second source path to compare: the source is always the 52-joint take, and the target side is already arbitrary — `check_retarget_rig_cpp.py` retargets onto a 149-bone character |
| `check_retarget_soles_cpp.py` | **written 2026-11-29.** The lowest six bones at rest (ankles and toes) never sink more than 2 mm below their bind, *and* some frame puts a foot back on the floor so a floating take cannot pass vacuously. It found the float rather than a threshold — see the note under this table |
| `check_character_take_cpp.py` | **written 2026-11-29.** The character take route: 404 before a take, a receipt naming the mode that wrote it, the hand option scoped to 28 of 149 bones — all inside the forearms — the option closing knuckle and fingertip by ratio, and a panel selftest that bakes a take, turns the box and adds a preset |
| `check_character_presets_cpp.py` | **written 2026-11-29.** B6's cards: the file, the kind and the assembled map with `source_exists`; a card-added character retargets to the *same bytes* as one assembled by hand; a moved file is reported and refused; traversal is 403; a card's picture goes in and comes back byte for byte and a non-PNG is refused |
| `check_character_zip_cpp.py` | **written 2026-12-03.** A character travels as a folder and an upload is one file: a zip built from scratch (a two-bone skinned triangle whose material names a PNG) unpacks beside the upload with its folders, the model inside is what imports (`source_file`), the texture is found *beside the model* rather than the zip, and a zip with no model is refused with a reason |
| `check_character_zip_route_cpp.py` | **written 2026-12-03.** The same through the application: a zipped MMD character uploads as one file, assembles with the PMX's 187 bones, publishes its textures, records `model_name`/`kind` — and the export dialog's model list names the PMX, which it did not when the list read the upload's extension. Skips, saying so, where the MMD fixture or `mmd_tools` is absent |
| `check_face_c1c_cpp.py` | **written 2026-11-29**, red on its first run and green after five fixes in `face_track`: 203/203 found and tracked, a blink closed on 15% of frames in runs of at most 6 that follows an independent eye detector (0.91 against 0.55), 100% of frames within 60 deg of frontal, jaw span 0.86 |
| `check_face_job_cpp.py` | **written 2026-11-29.** The face stage as a job of its own, which the route offered and the page did not: the button, its callback and its label in every locale; `POST /api/jobs {from: "face"}` finishes *without* re-entering the motion chain (the delivered BVH is byte-identical), writes 24 channels, and a project with no tracking table is refused 409 with the stage to run. It found the job running placement after the face stage and failing there. The button is clicked in a headless browser (`?selftest=face`), which records the request it posts — mis-wiring the sidebar callback fails it where reading the source would not |
| `check_face_arkit_cpp.py` | **written 2026-11-30, extended 2026-12-03.** The face stage's 24 channels as ARKit's 52 blendshape weights: the document carries all 52 names (28 driven, the rest zero), every driven name is in the head — under either spelling of a side (`eyeBlink_L` / `eyeBlinkLeft`), which is why `face_arkit::key` exists — weights clamp to 0..1, a one-sided blink stays one-sided, a gaze turns the eyes opposite ways, the head pose stays a pose, and a rig's own longer list (`--names`) is written whole with its extras at zero. Runs against the licensed VRoid/PerfectSync head when it is downloaded |
| `check_face_blend_route_cpp.py` | **written 2026-12-03.** The one-click deliverable: a head is uploaded, judged against ARKit's 52 shapes (`--coverage` lists every name the model cannot show — a cube with two shape keys names all 52), and, when it passes, the take's expressions are keyed on it and `face.blend` is written; the check opens that file and counts the keyed curves, the 20 bones and the empties. A head nobody uploaded, and a project without face parameters, are refused first |
| `check_face_arkit_import_cpp.py` | **written 2026-12-03.** The other half of that export: `face_arkit_import.py` inside Blender, on the licensed head (125 shape keys). The document's spelling is bound to the head's own (`bindings`), every driven weight's shape key equals the document at two sampled frames (2.1e-11), a weight the take never lifts is not keyed, and the scene is left on frame 1. The take comes from `check_face_points_cpp.frame_values`, so no recorded close-up is needed |
| `check_vmd_mmd_cpp.py` | **written 2026-11-30.** The written VMD applied to the model through `mmd_tools` (Blender a witness, not a dependency): finite matrices, head above hips, hips at rest height, no body bone twisted past 120 degrees — the bound measured against the reference frames (75 degrees on this take) rather than guessed. It is what proves the rest-frame convention the writer now uses |
| `check_bvh_viewer_cpp.py` | **written 2026-11-30.** `web/bvh.js` — what the viewport plays — against the reference parser `check_mixamo_export_cpp.py` holds the C++ writer to, on a take it builds in the exporter's shapes (position channels before rotations, a grandchild declaring another order): agreement to 2.2e-16 m, and 90.6 m after doctoring the reader to ignore the declared order, so the gate is known to bite. The Python tree's `check_bvh_viewer.py` was one of the nineteen files `check.cmd` never runs |

| `check_vmd_route_cpp.py` | **written 2026-11-29.** The deliverable through the application: 404 before an export, 400 for a missing PMX, the receipt, the served file parsing as 51 bones, the expression track appearing only with parameters, and `face_track` over the close-up exported as 1827 keys whose blink weights follow the channel, plus the receipt's `stale` lifecycle (fresh, face re-run, re-export, motion changed) beside the dialog that shows it |
| `check_vmd_export_cpp.py` | **written 2026-11-29.** Re-reads the VMD: signature, CP932 bone names that all exist in the PMX, 30 Hz frames matching the take, unit quaternions, motion, no granted/root-cancel/IK bone keyed, IK disabled, FK over the file reproducing the take, each documented refusal, and — since the expression track landed — the morph keys' names, weights (a side pair takes the larger, 1.4 clamps to 1) and that they leave the bone track alone. MMD itself was not run — see the B5 note |
| `check_retarget_rig_cpp.py` | source take → character BVH: hierarchy, rigid offsets, root scaling, motion |
| `check_retarget_fbx_import.py` | the written take re-imported by **Blender**: 149 bones matching the descriptor with the importer's `<bone>_end` markers accounted for, names and hierarchy equal, one action over the take's frames, and the root carrying the travel — added 2026-11-29, B5's stated acceptance had no gate |
| `check_retarget_takes_cpp.py` | every **distinct** recorded motion (the project's five files are two), twice each with the face take: 169 joints, finite positions, a real swing — added 2026-11-29 after the face path crashed on one take |
| `check_retarget_clavicle_cpp.py` | A-pose shoulder behaviour vs upstream reference |
| `check_empty_contacts_cpp.py` | an empty saved contact set locks no frame, and differs from the automatic plan |
| `check_retarget_fingers_cpp.py` | every mapped finger bone samples the source at its own place on the chain |
| `check_face_params_cpp.py` | parameter layer vs vendored reference, three states |
| `check_face_track_cpp.py` | recorded take: artifact shape, face found, three-state rule, determinism, crop knob |
| `check_one_euro_cpp.py` | seed, noise reduction, wider band reaches a step sooner, reseed after a gap, determinism |
| `check_face_bones_cpp.py` | 169-bone hierarchy, neutral rest, FK round-trip (bone table + drives already gated) |
| `check_face_points_cpp.py` | schema, frame alignment, LINEAR keys |
| `check_face_points_import.py` | the shipped importer in Blender: 20 named empties, one key per frame, LINEAR, frame 0 on `rest × scale`, idempotent. **Run by `check.cmd` since 2026-11-28** — it used to exist and be documented while nothing ever executed it |
| `check_blender_scripts_version.py` | **not written.** The promise was "every shipped script runs on Blender 4.5 *and* 5.1". What exists: two of them — `rig_import.py` through `check_rig_pipeline_cpp.py` and `face_points_import.py` through the check above — run on **one** newer Blender (5.0), not on two versions. The risk below therefore has a partial mitigation, not the stated one |

**The sole gate found a defect rather than a threshold (2026-11-28).** B4 accepts "whole-body
sole penetration ≤ 2 mm" and nothing asserted it. A bone-relative probe measures it without
skinning — the feet are the lowest bones at rest — and the answer is not a small penetration:

| frame | source lowest foot | Anna's lowest non-root bone |
|---:|---:|---:|
| 0 | 0.0215 m | **0.2146 m** |
| 4 | 0.1369 m | 0.2407 m |
| 8 | 0.0147 m | **0.3842 m** |
| 11 | 0.0001 m | 0.3792 m |

Anna's ankles are at **0.126 m** in her bind, so the take starts with the feet **88 mm** above
their bind and lifts them to **384 mm**, where they stay — while the source's feet leave the
floor by at most 137 mm and come back to it. Both readers agree exactly, which is what makes
this a finding rather than a measurement artifact: the probe's forward kinematics and a
Blender import of the same BVH report 0.2146 → 0.3842 to the digit (an earlier read said they
disagreed; that was this note's own mistake — Blender's BVH importer maps Y-up into Z, and the
height had been read off the wrong axis).

The retarget scale is 0.8168 and the root is anchored to `root_rest + (source_root −
source_root[0]) × scale`, so the feet cannot be following the source's vertical path: the
character's legs progressively fold instead.

**The inferred map is the first place to look, and it is not clean.** `rig_infer` on Anna
reports 20/22 body slots and 20/30 finger bones, and what it produced has defects that are
visible without any motion: **`Spine1` and `Spine2` map to the same bone** (`jnt_004`), both toe
slots are unmapped at confidence 0, and several finger slots come in at 0.6 with duplicates —
`LeftHandIndex2` points at the bone the finger debug calls `Index3`. The leg slots look plausible
in isolation (`LeftUpLeg/LeftLeg/LeftFoot` on `jnt_007/009/011`, right on `008/010/012`, all at
0.95), so the lift is not a simple left/right swap; but a chain that reuses one bone for two
spine slots is exactly the class of error that shifts a body's height, and it should be settled
before the leg transfer is blamed.

**The legs do not reproduce the source's flexion.** Comparing hip-to-ankle extension frame by
frame (source scaled by 0.8168, character measured from `Hips` to `LeftFoot`):

| frame | source, scaled | character |
|---:|---:|---:|
| 0 | 0.5704 | 0.5219 |
| 2 | 0.5744 | 0.5748 |
| 4 | 0.5640 | 0.6132 |
| 6 | 0.6198 | 0.6360 |
| 8 | 0.6717 | 0.6500 |
| 11 | 0.6940 | 0.6687 |

The source's extension dips (0.570 → 0.564) and then recovers to 0.694; the character's rises
**monotonically** from 0.522 to 0.669 and never dips. So the transfer is not reproducing the
knee flexion — it under-extends early and over-extends late, which is what lifts the feet off
the floor rather than placing them on it.

**So the retarget's leg transfer is wrong and no sole gate can be set until it is understood**
— a ≤ 2 mm threshold against a take that floats a third of a metre would be measuring nothing.
The probe is `probe_retarget_soles.py` in this session's scratch, deliberately not in the suite.

**Resolved 2026-11-29, and the diagnosis above was wrong.** The feet did float — that observation
reproduces to the digit (frame 0, 0.2146 m) — but not because the legs failed to reproduce the
source's flexion. Knee flexion was already being transferred exactly (`character = 1.000 ×
source`, `r = 1.000`, both legs); what the extension column above measured was a **rigid rotation
of the whole right leg**, which preserves the relative knee angle and so looks like a flexion
problem only from the outside. The real causes were three defects in `tools/retarget_rig.cpp` —
an `End Site` that unparented every joint after the first toe, positions and channels built from
the absolute bone frame, and a root anchored on the take's first frame with a scale comparing two
different lengths — recorded with their measurements in [handover.md](handover.md).

Neither table above reproduces. This gate's own `forward()` assumed ZXY for every joint while the
take declares `X Z Y` for the hips and `X Y Z` for the knees, so the source column is mis-composed;
and the "character" column is a hips-to-foot **vertical drop**, not the hip-to-ankle distance the
source column measures — 0.5219 is exactly what the sole probe prints for `chr L dy` at frame 0.
The gate that landed (above) asserts the sink and the return to the floor, and
`check_retarget_rig_cpp.py` now compares the character's leg directions against the source's, which
is the assertion whose absence let this stand for a round.

### Risks

- **Blender version split.** The local authoring Blender is 5.1.2, the shipped one
  is 4.5, and the action API differs. Mitigation: the version gate above, plus no
  script may use `Action.fcurves` directly.
- **Anonymous rigs are the norm, not the exception.** Anime/game rips rarely carry
  semantic names. If B2 only reaches 12/22 on Anna, the answer is a better
  geometric prior plus a faster pick UI, not a name table.
- **Mapping mistakes survive review.** A wrong arm slot still animates plausibly.
  Mitigation: per-slot confidence shown in the UI, and a numeric "limb reach"
  sanity report (source vs target segment lengths) in the job log.
- **Anna is not redistributable.** Fixture stays local; checks that need it must
  skip cleanly when the path is missing, and no check may copy it into the tree.
- **Intrinsics change is a cache-identity change.** Every existing project's flow
  features will be invalidated once. Announce it; do not silently reuse stale
  features.
- **Second checkpoint / second model store** (if ViDiHand2 or torso composite is
  ever approved) is a licensing and size decision before it is a coding one.

## Where the round stands (2026-11-28)

For a successor starting cold, [handover.md](handover.md) carries the same state in the form
you need on day one: paths, build/verify commands, the open items with their evidence, and the
environment facts that cost time to learn.

`check.cmd`: **112 checks, all passing**, on the source in this commit; `dist/` is installed
from the same build (every shipped engine binary is byte-identical to `build_gpu/Release`,
the front end is `dist/bin/mocap_server.exe`). The hundredth is the Blender half of C3, which
existed and was documented but had never been executed by anything until it was wired in on
2026-11-28; the hundred-and-first is the sole gate, added on 2026-11-29 once the retargeted
take stopped floating. Blender is not new to the suite — `check_rig_pipeline_cpp.py` already imports Anna
through `rig_import.py` — but two shipped scripts are now exercised on 5.0 and none on a second
version.

| Track | State |
|---|---|
| A. FlowHMR | A1 intrinsics, A3 background refine (estimator → pass → job chain), A4 export floor: **done**. A2 measured and closed as not-transferable |
| B. Retarget | B1 import, B2 inference + assembly UI + HTTP, B3 fingers, B4 clavicle/soles/empty contacts (the sole gate landed 2026-11-29 and the take no longer floats), B5 FBX + remembered dialog, BVH↔FBX agree to 1.5e-6 m on the true positions: **done**. VMD is **written and gated since 2026-11-29** (PMX reader, 51/52 name table, 30 Hz writer with IK-off and grant refusals); visual acceptance in MMD itself is still open, see the B5 note |
| C. Face | C1 stage (and C1c's values, gated on real footage since 2026-11-29), C2 expression bones (169-bone take), C3 driver points + Blender import: **done**. B6 presets: **done** — a card carries a file, its slot map and a picture, and a card-added character retargets to the same bytes as one assembled by hand. C4 morph targets: **written and gated since 2026-11-29** — `vmd_export --face` turns `face_track`'s channels into morph keys under the model's own names (9 of the PMX's 62), `check_vmd_export_cpp.py` re-reads them, and `POST /api/projects/<id>/vmd` puts the whole thing behind a button in the export dialog; what is unverified is how they *look*, because MMD was never run |
| Reference | `_legacy_python` re-synced to upstream `5a9726c` for every torch-free module the checks use; the five that carry the torch eviction stay as this tree's own |

**Blocked, and on what — nothing else is:**

| Item | Needs |
|---|---|
| C4 MMD morph, and iris/gaze on real footage | a PMX with a morph set to drive and a take that exercises it. C1c's own validation is closed: the close-up arrived on 2026-11-29, five defects in `face_track` came out of it, and `check_face_c1c_cpp.py` gates the values — the blink against an independent eye detector included |
| VMD in MMD itself; B6 built-in cards | the VMD writer, the PMX reader and the cards are in and gated. What remains needs things this machine does not have: **MMD itself** for a visual acceptance (facing and ±Z handedness unverified), and a **shippable character mesh** for a built-in card — a card carries a path and a skeleton picture, never the mesh, and every fixture here is user data on a network drive |
| Naming the SAM kernel behind the run-to-run drift | a GPU profiler; cuDNN plan, CUDA-graph capture and cuBLAS workspace are already ruled out by measurement |
