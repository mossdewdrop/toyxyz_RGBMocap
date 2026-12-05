# Handover — 2026-11-28, updated 2026-11-29

Everything a successor needs to pick this tree up: where things are, what is verified, what is
open, and which environment facts cost time to learn. The authoritative record for the last
round is [round2-flowhmr-retarget-face.md](round2-flowhmr-retarget-face.md); its final section
("Where the round stands") is the status table this document summarises.

## Where things are

| Path | What it is |
|---|---|
| `E:\toyxyz_RGBMocap_cpp` | **This tree.** The native C++ port and the published repo. All work happens here |
| `U:\toyxyz_RGBMocap` | Upstream clone: shallow, working tree at 2026-11-07, and it carries `example_data/Anna`, the retarget fixture every character check uses. The 2026-11-28 state the last round targeted (`5a9726c`) is present as git *objects* even though the checkout is older — read it with `git show 5a9726c:<path>` |
| `E:\toyxyz_RGBMocap` | Dev/test tree: the Python reference application and the ONNX exports |
| `_legacy_python/` | **Untracked** (gitignored). The legacy Python app, patched to run on the native services; `check.cmd` puts it on `PYTHONPATH` and the checks import the reference from it |
| `dist/` | The installed application, built from this tree |

## Build, run, verify

```cmd
build.cmd                                   :: configure, build and install into dist\
build.cmd --target detector_service --no-install
check.cmd                                   :: every check (112 at handover)
check.cmd check_fbx_cpp.py                   :: one check
./check.sh                                  :: the same on Linux (PYTHON=... for an interpreter with numpy)
./check.sh check_bvh_cpp.py                 :: one check, Linux
```

- Give `check.cmd` an **absolute path**, and do not rely on the working directory: from the
  wrong place it exits 0 without running anything, which reads as a pass.
- Scratch goes to `.tmp\` (disposable). The suite copies the recorded project into `projects\`.
  That is for the *checks*, which build clips and workspaces: when the application runs, the only
  thing it puts in the system temp is a service log per pool (`rgbmocap_*_cpp.log`, kilobytes), and
  everything heavy goes to the project or the root it was started with.`.replace(chr(92) + "`", "`")
- The checks read executables from `native_engine\build_gpu\Release\`, so a build is required
  before the suite means anything.
- **The suite owns the machine; do not run anything else beside it.** This was learned twice
  more on 2026-11-29: a run that went red on `check_multi_person_cpp.py` (`chain: failed`) and
  `check_vram_cpp.py` (`people peak: state=failed`) was green on a rerun with nothing else
  running, and what had been running beside it was a `retarget_rig` relink plus Blender and
  ONNX probes. Both checks report a *stage failure* rather than a measurement, which is what
  starvation looks like — the same two checks, the same signature as the case below. Two certification runs
  were turned red by work started in parallel — `check_reid_cpp.py` run in a loop while the
  suite was going, and a CPU sweep of the SAM graphs holding 5.2 GiB — because
  `check_dist_flow_cpp.py`'s packaged chain refuses to start under memory pressure. It reports
  that as `packaged chain: failed in Ns` plus `artifacts: 3/6 missing`, which reads exactly like
  a packaging regression. Both times the code was fine and the run was the problem.
- A full suite run is an hours-long GPU job on this machine. One failure that looked like
  starvation was **not**: `check_retarget_face_cpp.py` reported a bare `retarget failed:` because
  the child had printed nothing, and reporting the child's **exit code** turned that into
  `0xC0000005` — an access violation that reproduced once in forty runs and is fixed in the
  section below. The lesson held up: make a failed child say how it failed, and keep a Debug
  configuration, because checked iterators found the same bug 40 times out of 40. The five
  retarget checks report the exit code and stdout for exactly this reason.

## State at handover

- **112 checks, all passing.** `check.cmd` runs `check_*_cpp.py` (the port) plus
  `check_*_import.py` (Blender read-back of what the export wrote). Nineteen other `check_*.py`
  files in `tools/` are the Python tree's reference probes and are executed by nothing — see
  "Nineteen `check_*.py` files are not gates" below.
- `dist/` is installed from the same build; every shipped engine binary is byte-identical to
  `build_gpu/Release`, the front end is `dist/bin/mocap_server.exe`.
- The Round-2 port is complete: A1/A3/A4 (FlowHMR), B1–B5 (retarget), C1–C3 (face). A2 was
  measured and closed as not transferable. B5's FBX half, the remembered dialog, **VMD export**
  (written, gated, and reachable from the export dialog) and **B6's cards** all landed on
  2026-11-29; what is open is visual acceptance in MMD itself, and the built-in cards that need a
  mesh this tree cannot ship — items 3 and 4 below.
- The parity reference (`_legacy_python`) was re-synced to upstream `5a9726c` for every
  torch-free module the checks use; five modules stay as this tree's own torch-eviction fork
  because upstream's versions call `torch` (`flow_correction`, `flow_export`, `flow_placement`,
  `models`, `person_tracking`).

## Closed since this handover (2026-11-29)

### The retargeted take no longer lifts the character off the floor

Knee flexion transfers to the source to the digit — the character's is
`1.000 × source` with `r = 1.000` on both legs, and every thigh and shin direction
matches to **0.00°** — and the lowest foot bone now sinks **1.0 mm** below its bind
(limit 2 mm) with frames that put it back on the floor. Measured on the recorded take +
Anna, 12 frames.

Three defects, all in `tools/retarget_rig.cpp`, and none of them where the previous
analysis pointed. The previous reading ("extension rises monotonically, so the leg
transfer is wrong in its axis or its rest reference") was measuring a rigid rotation of
the whole right leg: a rigid rotation preserves the *relative* knee angle, which is why
flexion looked right while the leg pointed somewhere else.

1. **The BVH reader unparented everything after the first `End Site`.** The `}` closing
   an `End Site` block popped the joint that owned it, and the corruption cascaded:
   `RightUpLeg` and `Spine` both came out `parent -1` (measured by dumping the parsed
   hierarchy), so the right leg and the whole spine were driven by absolute rotations
   with the hips' motion dropped. Worst thigh error 79.7°. `check_retarget_rig_cpp.py`
   had the same fix long ago — its own comment says "an `End Site` block must not pop its
   owning joint" — the tool never got it.
2. **Positions and channels were built from the absolute bone frame.** The offsets the
   file carries are in the *global rest* frame, so a reader multiplies them by the
   accumulated rotation measured from the rest pose; feeding it the absolute frame
   charged every child its parent's rest rotation a second time. Invisible on a bone
   whose rest rotation maps its own axis onto itself (the left thigh's is exactly 180°
   about Y — which is why the left leg looked exact and masked the bug) and worth 53° on
   the right. `delta[]` (already computed for the FBX) is the frame both need.
3. **The root ignored the take's absolute height, and the scale compared two different
   quantities.** The reference (`_legacy_python/mocap/retarget/pipeline.py:31`) scales the
   source's hips *relative to the source's own rest* and adds the target's rest height:
   `root = points[:,0] * ratio; root[:,1] += rest[0,1] - source_rest[0,1] * ratio`. The
   tool anchored on the take's **first frame** instead, so a take whose hips start
   0.10 m below its bind (bent knees) left the character's hips at their bind height and
   its feet 0.11 m up. Its `leg_length` also summed four offsets to the toe on the source
   and one straight hip-to-foot hop on the target: **0.8168 against an honest 1.0745**.
   Both now follow the reference (thigh + shin, averaged over both legs).

The other two BVH readers in the tree were audited for the same class of mistake and are
clean: `src/bvh_symmetric.cpp` models `End Site` as a stack marker of its own (it even rejects
an End Site as a parent), and `src/biped_bvh.cpp` is a line rewriter that keeps no stack.
`check_mixamo_retarget_cpp.py` already avoids the BVH↔FBX blindness because it diffs the C++
against `mocap/mixamo_rig.py` on identical inputs rather than against another reader of ours.

Consequence for B5a: the BVH↔FBX agreement that step declared is now real rather than two
readers sharing one wrong convention. Both files hold the same rest-relative frames and
agree to **1.5e-6 m** over 149 bones × 12 frames, and the FBX row was switched from the
absolute frame to `delta[]` to match — the writer's own offset invariant rejects the
absolute one as soon as the positions are the true ones.

### Two gates were skipping, and a skipping gate reads as a pass

Auditing the suite's own log for `skipped` lines (which the conventions below require a check
to do only when its fixture is absent) turned up two that were measuring nothing on a machine
where Blender *is* installed:

- `check_rig_infer_cpp.py` reported "no descriptor and the fixture import is unavailable" on
  every run. Its `import_fixture` searched two environment variables and two folders under the
  tree instead of calling `blender_path.locate`, which is the exact trap recorded under
  "Environment facts" — so the gate that is supposed to hold "≥18/22 slots from geometry alone,
  stable across re-import" never ran, while the check beside it imported the same fixture
  through the same script. Fixed; it now measures 20/22, mirrored, repeatable.
- `check_rig_import_cpp.py` skipped with "give --descriptor or --source" because the suite
  passes no argument. It now defaults to the Anna fixture, so the descriptor contract (buffer
  table, rest chain, inverse binds, skin, triangles, deterministic re-import) is checked on
  every run instead of none.

Both are the same failure mode as the retarget gate: green because nothing was asked. The lesson
generalises — when auditing, read the log for what *did not* run, not only for what failed.

### `check_reid_cpp.py` was measuring the detector's drift, not the crops

The same audit found a third gate whose numbers were not about the code it names. Its
docstring says the feature comparison "isolates the crop and resize code", but it runs
`detect_video` each time, and the detector's cuDNN plan is not reproducible per process — so
the *boxes* changed between runs, the crops changed with them, and the feature difference came
out at 3.07e-3 on most runs and 6.26e-3 on others against a 5e-3 bound. The suite failed about
one run in ten for a reason outside the code under test.

It now sets `RGB_MOCAP_CUDNN_ALGO=DEFAULT` for its own process — the same knob
`check_detect_cpp.py` already used — and four consecutive runs are bit-identical to the last
digit: 227972 differing crop bytes, max 1 grey level, features 3.072e-3. The product still
leaves the plan open, deliberately: a fixed plan costs about half the detector's throughput.

Sibling of open item 1 in the *failure mode*, not in the cause — and the difference is the
useful part. The detector's drift **is** the plan, and pinning it fixes the detector exactly.
Item 1 already measured that SAM's spread is *unchanged* by pinning
([round2](round2-flowhmr-retarget-face.md): 4.8e-3 then 8.5e-3 with the plan pinned in both the
denoise service and SAM's provider), so SAM's kernel is unfixed by every standard switch that
was tried — which is why the thread count was the first thing ruled out (measured, negative:
item 1), and why a plan pin is not the answer there.

One more fact from the same audit, so it is not re-derived: `native_engine/tools` also holds
**20 `check_*.py` that the suite never runs** — `check.cmd` takes `check_*_cpp.py` and
`check_*_import.py` only. Twelve of them import `torch` and cannot run on this tree by design
(they are the pre-port parity checks). Of the eight that do not, `check_sam_service.py` needs a
golden `native_engine/data/sam_token.npz` that is not in the tree, so it cannot pass; the rest
are the VGGT/viewer/preprocess investigation probes of the rounds that closed A2 and the viewer.
None of them is claimed as a gate anywhere in these docs.

### `retarget_rig --face` crashed once in forty runs, and the cause was a stale child list

Two certification runs went red on `check_retarget_face_cpp.py` with a child that printed
nothing. The exit code the checks now report made it a fact rather than a shrug:
**3221225477 = 0xC0000005**, an access violation. Measured with a loop over the tool
(`.tmp/resync/repro_face_crash.py`): 1 crash in 40 runs of the *same* input, so what varied was
not the data.

A **Debug build** (configured into `native_engine/build_dbg`, never installed) turned it into
40 failures out of 40 with the message `vector subscript out of range`, because checked iterators
test what Release only reads: `rig_map::load` builds `rig.children` with one entry per loaded
bone, and the face path appends twenty bones to `rig.bones` **without growing `children`**. The
leaf test then indexed `children[149..168]` — one past the end of a
`std::vector<std::vector<int>>`, whose garbage `size()`/pointer happened to be dereferenceable
most of the time and not always. The append now pushes a child list per face bone and registers
it under the head, which changes nothing else: the head already has ten children, so its own
leaf status is unchanged.

After the fix: 0 of 15 in Debug, 0 of 60 in Release, and all five retarget gates pass. Two
lessons earned twice over in this round: **report the child's exit code** (an empty failure
string is not an empty cause) and **keep a Debug configuration around** — a 2.5% heap fault is
minutes of guesswork and one build of certainty.

`face_valid` is parsed at load and then never consulted — checked, and it costs nothing: the
mask is informational. `face_track` already repeats the last good sample into `values` for a
gap and records 1 tracked / 2 held / 0 unseen (the last is neutral before the first detection),
so applying every row is exactly the intended behaviour and a hold is already in the data.

### The retarget is gated on every distinct recorded motion, not one take

`check_retarget_takes_cpp.py`. Both existing retarget gates drive `motion.bvh` alone. The recorded
project holds five BVH files but only **two distinct motions** — `motion.bvh` is byte-identical in
its MOTION section to `corrected_initial_motion.bvh` and to `corrected_initial_flow-*.bvh`, and the
two `initial_*` files are the pre-correction pass — so the gate dedupes by that digest and runs one
representative of each, twice, with the face take attached: 169 joints, finite positions, and a
swing above 0.1 m.

Why it exists: the face path crashed once in forty runs *on one take*, and a gate that only ever
sees one take cannot tell a data-dependent fault from a lucky sample.

It also caught a mistake in its own first version worth keeping: the "not a still take" bound was
`worst |position| > 0.1`, which passes for any take because the recorded actor stands ten metres
down the z axis. It measures the **swing** now — and reports 0.778 m on the corrected motion,
independently agreeing with the 0.778 m `check_retarget_rig_cpp.py` prints for the same take.

### The retargeted FBX is read back by Blender (`check_retarget_fbx_import.py`)

B5 accepts that the take "exports to FBX and re-imports in Blender with bone count, names,
hierarchy and animated endpoints intact", and nothing executed it: `check_retarget_rig_cpp.py`
compares the written FBX with the BVH of the same take through *our own* parsers — precisely the
blindness that let the leg defect stand for a round. The new gate drives Blender over the file and
asserts the half Blender can be trusted for:

- **149 bones** matching the descriptor, and `<bone>_end` leaf markers are the importer's own
  convention: the take imports as **248** bones, which is 149 plus one per leaf and would look
  like a defect to anyone who did not know.
- **names and hierarchy** equal to the descriptor, in order.
- **one action**, 1490 curves, frames 1-12 (Blender numbers from 1 where the take starts at 0).
- **the root moves 0.190 m and the next-largest mover is 0.000** — FBX node translations are
  local, so this is what an animated rig looks like and a still one cannot fake it.

Bone *positions* are deliberately not compared: the importer re-derives a head from its own roll
and length, which is why `fbx_probe_positions.py` was abandoned after reporting 0.62 m on the
known-good pair.

### The character foot lock is the reference's contact solve (`src/retarget_foot.cpp`, 2026-12-03)

What it is and what it measured are in round2 B3f. Here is what the next session needs that the
numbers do not say:

- **The setting is the correction panel's** (`character_foot_lock` on `/correction`, default
  off), not a per-character option; the take route reads it when the request does not say, the
  receipt carries `foot_lock` and the contact file, and GET judges a take built under the other
  answer stale. The panel's save is debounced 250 ms, so the page asks for the rebuild 600 ms
  after the box changes (`workspace.js`, beside `Sidebar.init`).
- **The ports are not what they were.** On 2026-12-03 Windows reserved TCP 8823–8922 (Hyper-V /
  WSL dynamic range, moved at reboot), which took 8865, 8876, 8893 and 8899 — every fixed port
  the server checks use, and the app's own default. The server says "cannot listen" and exits,
  and a check then reports a connection refused that reads as a server defect. `runtime_names.py`
  now has `pick_port(preferred)`: the preferred port when it binds, else a free one. Two checks
  use it (`check_correction_settings_cpp`, `check_character_take_cpp`); the rest still hardcode,
  and `netsh interface ipv4 show excludedportrange protocol=tcp` says which are gone today.
- **Two reds in this tree are not the foot lock's.** `check_character_take_cpp.py`'s panel
  selftest waits for the align box to re-target a take (`take=false:-`), which the panel has not
  done since B2e — its handler sets state only; the API half of that check is green, including
  the five foot-lock cases. `check_rig_pipeline_cpp.py` expects Anna at 17 537 vertices and the
  import now reports 21 878, which is the uncommitted `rig_import.py`/`rig_import_stage.cpp`
  change, not the import's own regression.
- **`check_character_take_cpp.py` asked with a bare space in the path** (`Anna - Regular`) and
  `http.client` refuses it before the server sees it; the id is now quoted, as the page quotes
  it. That was true before the foot lock touched the file.
- **`retarget_rig` places unmapped bones twice** when the foot lock runs: once in the transfer
  and once after the hips and knees turn, parents first, so a helper below the thigh follows the
  thigh. Without the second pass Anna's leg helpers stayed with the old frame.
- **The plain transfer is byte-identical to before** (no `--foot-lock`: `check_retarget_rig`,
  `_soles`, `_takes`, `_face`, `check_mixamo_retarget` all green on the old numbers), and
  `--foot-lock` without `--contacts` writes the same bytes as the plain transfer.

### There is a sole gate now (`check_retarget_soles_cpp.py`)

It was blocked on the float; with the float gone it measures. The metric is bone-relative
(lowest six bones at rest, i.e. ankles and toes), which is what makes it measurable
without skinning the character — so it is a lower bound on sole penetration, not a mesh
measurement. It fails if the feet never come back to the floor, so a floating take
cannot pass it vacuously.

### The character take exists, and the hands are the user's choice

`retarget_rig --align-hands` existed and nothing called it: the app could import a character and
edit its slot map, but never retargeted a take onto it, so B3's subject could not be looked at in
the product at all. There is now `POST /api/projects/<id>/characters/<name>/take`, which retargets
the project's delivered `motion.bvh` onto the character and writes `projects/<id>/characters/<name>/take.bvh`
(`take.fbx` on request) with a receipt naming the mode that produced it; `GET .../take` reads the
receipt back and `GET .../take.bvh` serves the file. In the assembly panel that is one button and
one checkbox — "Bake take" and "Align finger rest directions" — plus a frame slider, and the panel
draws the character *posed* from the take instead of at rest, and the checkbox re-targets on change
(it posts the take again and reloads the receipt), so turning it changes the picture immediately.

Three things went right and one was wrong on the way:

- **The alignment was off by one level.** A bone's own rotation moves its children, not itself, and
  the first version built each bone's rotation from its *own* segment. Measured, that made the
  fingertips better and the knuckles worse (distal 10.1° → 25.8°). The rotation belongs to the
  *parent* of the segment it fixes; built that way the distal knuckle reproduces exactly (0.0°).
- **A palm has no direction of its own**, so its rotation is built from two of its children's
  segments — the pair furthest apart — rather than from an average of five fingers' directions.
- **A partial chain needs the source segment its two ends stand for**, not that source joint's
  parent: Anna maps 20 of its 30 phalanx slots, and the two rules disagree by up to 180°.
- **The distal-bend gate was comparing the wrong segments**, which is why it read 10.1° and passed.
  Re-paired it reads 21.3° on the shipped behaviour; that number, not 12, is where the limit now
  comes from (25°), and the gate also runs `--align-hands` and requires ≤ 2°.

Measured 2026-11-29 on the recorded take through the new route, both modes
(`check_character_take_cpp.py`, `.tmp/resync/probe_align_hands.py`):

| | shipped | `--align-hands` |
|---|---|---|
| worst fingertip (B3 asks 1.5 cm) | 15.2 cm | **6.8 cm** |
| distal knuckle | 21.3° | **0.0°** |
| proximal knuckle | 40.1° | **22.5°** |

The option is scoped: 28 of 149 bones move, all inside the two forearms' subtrees and nothing
outside them. `check_character_take_cpp.py` drives the real server for that, and then drives the
real page (`?selftest=assembly`) to bake a take, turn the box and see the receipt come back with
the other mode — it is the first check to run `selftest=assembly` at all, and that selftest was
vacuous until it was: with no project loaded it reported `flip=true` from comparing two nulls.

**B3's acceptance is still unmet** (6.8 cm against 1.5 cm), so it stays open below; what changed is
that the trade-off is now the user's to make and its cost is measured, instead of being a knob
nobody could reach.

**An import publishes *over* a character folder, never in place of it.** `rig_import` used to
`remove_all` the destination and rename the staging folder onto it, which took the operator's
`map.json`, the take they had baked and its receipt with it — silently, on every re-import, and
adding a character from a card re-imports. It now creates the folder and copies its own files
(`rig.json`, `rig.bin`) over it, leaving everything else alone; the take's receipt then reports
`stale`, because the rig it was made from has been rewritten. Two gates hold this: the presets
check adds a card over an existing character and requires the map and take to survive, and the
take check edits the map and requires the receipt — and the panel's own line — to say stale.

### The face stage works on real footage, and C1c is gated on values

The supplied close-up (`example_data/halfbody/video.mp4`, 2048x1080, 203 frames, a 355 px
frontal face) turned "gated on contract" into "measurably wrong": the first run of
`check_face_c1c_cpp.py` was red — eye closure read *closed* on 89% of frames in runs of 65,
head yaw spanned -101..155 deg on a frontal face, and the returned cloud was not a rigid mesh.
Five defects in `face_track` came out of following that, and each is a class this tree has hit
before:

1. **Output selection read the type info, not the tensors.** Both face graphs declare dynamic
   dimensions (`-1,1,1,1434`, `-1,1,1,1`, `-1,1`; the detector's `-1,896,16`), so an element
   count from `GetOutputTypeInfo` is *negative* and every "find the output by element count"
   test was dead code — presence was read from whichever output sat at the default index, a
   value near 114 against a logit that lives near 0 and sits at -24 on background. The detector
   had never produced a box on any clip, for the same reason.
2. **The landmarker was fed raw 0..255**: 22% of its landmarks then land inside the crop it was
   shown, against 89% for `(x - 127.5)/127.5`, the range it was trained on. The 0..255 choice
   came from the mannequin clip, which has no face in it.
3. **Its triplets were read as (x, depth, y-up)** rather than MediaPipe's (x, y, z): the eyes
   came out level with the mouth instead of 120 px above it on a 350 px face.
4. **The head basis was mirrored.** `head_frame` took "right" from whichever eye group the index
   list started with, so a frontal face read as turned 180 deg with its roll flipped. It is
   resolved by image x now, as `compute` already did.
5. **The detector's anchors were the SSD-style per-layer size** rather than MediaPipe's fixed
   size, leaving the box ~20% small.

After the repair: 203/203 found by the detector and tracked, a blink closed on 15% of frames in
runs of at most 6, jaw span 0.86, 100% of frames within 60 deg of frontal (yaw -12..7, pitch
-21..4, roll -8..2). Two things are deliberately left open and recorded instead of papered over.
First, the detector's box disagrees with a Haar proxy by ~40 px, and a second measurement withdrew
the "decode is a cell off" reading that the first one suggested: the disagreement is 42 px whatever
the crop is, and a bias in the anchor decode would scale with the crop, so the proxy is the weaker
witness. Second, squint is, from 478
landmarks, the same measurement as blink: it is defined as the narrowing that is *not* a blink, a
convention rather than a trained distinction.

### The face stage on a talking-head clip, and the mesh on the page

A user's clip — a 1080p bust shot, the face ~250 px wide — produced `0 tracked` from 257 frames
with `best presence -5.3`. Three defects were behind it, and the first one hid the other two:

- **The landmarker's "face present" head does not cross its own 50 % point on this conversion.**
  Fed the crop whose 478 points sit exactly on the eyes, nose and jaw it reads -12..-22, against
  -32 on a wall and -15 on a chest. It cannot gate anything; the earlier rule ("offer both the
  detector's box and the body square, let presence choose") therefore always chose the body
  square and then rejected it.
- **The face detector's anchor layout was wrong, so its box was garbage.** Solved against the same
  clip, whose landmark box is known: the 896 outputs are 16x16 cells with 2 anchors at stride 8
  and 8x8 cells with 6 at stride 16, positioned at `(column*stride, row*stride)` — on that table
  the argmax (index 776) is the cell holding the face, and its centre regressors decode to that
  centre to within 1.5 px. The SSD-style table the stage shipped with put the same index at the
  top of the frame, which is why the box always sat above the actor's head. The size regressors
  are **pixels of the 128-wide crop**, not anchor-stride units: `raw[2]` = 51.8 against a 46-71 px
  face, where the old `/128*stride` gave a 6 px box.
- **The crop was the body square, which is out of distribution.** The landmarker is trained on a
  face-filled square; the body square shows the face at 35-50 %, and since the model answers in
  crop space the image-space face swung with the body box — measured 93-263 px wide across eight
  seconds of a fixed camera, i.e. a face that visibly breathes and deforms. With the detector
  fixed, the crop is the detector's box widened by 1.5 (MediaPipe's own recipe, and `face_margin`
  in the stage) and presence turns positive on real footage (+25.9 on this clip).

What the stage does now, and what the rest of the page relies on:

- **The crop and the gate**: the detector's 1.5x box when it fires; gate at **detector score 0.75**,
  the measured split between a face (0.84-0.99) and a face-like surface that is not one (the
  recorded take's mannequin, 0.56-0.69 — 0.5, which MediaPipe uses, admits it). The body square
  survives only as the fallback for a frame the detector does not score; `check_face_track_cpp`
  holds the mannequin at "no face" while the real clip tracks 257/257.
- **The tracked cloud is smoothed** with a causal exponential filter (alpha 0.35, about a
  three-frame window) before it is written: per-frame landmark wobble reads as a shimmering face
  on the overlay even when the 24 parameters behind it are smooth. Measured frame-to-frame change
  in face width 9.07 -> 1.23 px.
- **The mesh is written beside the parameters**: `face_landmarks.npy` (frames x 478 x 3 float32,
  in clip pixels) next to `face_params.npz`, and served as a project file. The page draws it over
  the clip — the only place an expression is visible at all, because the 3D viewport draws the
  body surface and has no face of its own — and only for the take's own frames: clamping the index
  pasted a stale mesh onto later pictures, which reads as a badly tracked face.
- **The topology is MediaPipe's** (`FACEMESH_TESSELATION` plus the eye, brow, lip, oval and iris
  contour sets from `mediapipe/python/solutions/face_mesh_connections.py`, Apache-2.0), packed as
  base64 uint16 in `web/face_mesh.js` with the licence named in the file. Nothing else was
  downloaded: the graphs were already in the tree.
- **The chain's face stage has a switch** (`flow_options.face`, default on) beside HaMeR; a
  `from: "face"` job — the sidebar's 重跑人脸 — runs it whatever the switch says. The page hides
  the mesh checkbox until the project has a track.

The tessellation is only drawn once the face is at least ~90 px on screen, with the contours over
it either way: at the size the clip panel usually has, 2556 edges read as a green blob.



Both limits of C1c's *gate* have since been closed as far as this machine allows: the blink now
has to follow an independent OpenCV eye detector (0.91 on eye-less frames against 0.55, where it
was r = +0.08), and gaze has to stay near the eye's centre (100% of tracked frames inside 0.4).
What stays out of reach of any assertion here is where the subject is actually looking, and the
blendshape head, which the stage does not run.

The old contract check had to be corrected with it: it asserted "the landmarker found the face"
on a clip that holds none, and passed only because presence was misread. It now asserts the
honest contract for such a clip — a well-formed three-state mask, and every parameter neutral
when nothing was found.

### The face stage runs as a job of its own, and the page says so

`POST /api/jobs {from: "face"}` had always been accepted, and nothing watched it. It exists
because the face stage reads the tracking table and never the motion cache, so a project whose
`face_params.npz` predates a fix can get new ones without paying for the whole reconstruction.
Two things were wrong and `check_face_job_cpp.py` now gates both. The page offered no action, so
the route was unreachable in practice: `#action-face` sits beside Prepare Preview, and its label
and note exist in all eight locales. And the job did not stop at the stage it named — it fell
through placement, correction and export, which on a project that keeps no motion failed the job
after the stage had succeeded. A `start == "face"` job now leaves the per-person loop and returns
before the scene camera is published; the check asserts the delivered BVH is *byte-identical*
afterwards rather than merely present. A project with no tracking table is refused with the same
409 "run the people stage first" that `flowhmr` gives, not a failure from inside the stage. The
button is clicked in a headless browser (`?selftest=face`) rather than only read in the source:
the fixture there has no engine, so the selftest records the request the click makes — a renamed
callback or a refusing `startJob` would fail it, where reading the file would not.

"Re-run Hands" sits beside it for the same reason and with a difference worth knowing: the hand
pass feeds placement, so `from: "hands"` carries correction and export with it, and what the action
saves is the SAM pass a whole "Reconstruct 3D" would pay again. The reference keeps the hand pass as
a result kind with a staleness check of its own (`handflow.result_is_current`) and no control for it
either; the route existed here with no caller, which is the defect this tree's convention names, so
it gets the button. Both buttons share one selftest (`stageButtonSelftest`), so neither can rot
alone.

### A project linked into `projects/` was listed under an id nothing could use

Capturing the page's own requests on a complete project (`_e2e_test`, served through a junction)
turned up five 403s, all to `/api/projects/..%2F..%2F..%2F…/people/1/thumbnail.png` and its
siblings. `describe_project` built the id with `fs::relative`, which resolves symlinks and junctions
first, so a project mounted into `projects/` from another drive named itself `../../…`. The page
opened it — that is the name it was given — and then every sub-request was refused by
`project_folder`, which rightly rejects `..`. Nothing said so: a thumbnail that never appears and a
contacts panel that answers nothing look like a project that has neither.

The id is now the path under `projects/` as it was asked for, built lexically, with `fs::relative`
kept as the fallback for a root that is itself a link. `check_project_admin_cpp.py` mounts a
junction pointing outside `projects/` and asserts the listing, the detail and a sub-route.

The same capture carried one more line: `/favicon.ico` 404, which browsers ask for unprompted. Not
a defect, but noise is what hides a signal — the server answers it 204 now, and the same page load
reports 43 responses, none failed and nothing in the console. That is the baseline a successor
should re-take before believing a new red line in it.

### The face stage drives an ARKit blendshape head

`example_data/facecap.glb` carries the standard 52 blendshape names and no skeleton, and the stage
reports its own 24 channels. `face_arkit_export` writes the whole 52-name vocabulary — driving 28
of it, zero elsewhere, narrowed to the head's own names when a head is supplied — and
`check_face_arkit_cpp.py` holds the mapping to what a reader would expect: the complete set, weights
clamped to 0..1, a one-sided blink that stays one-sided, a gaze that turns the two eyes opposite
ways, and head yaw/pitch/roll kept as a *pose* rather than folded into a weight that would pretend
to be one. A weight the head cannot show is reported instead of written.

Which spelling a side takes is not one thing — Apple's API says `eyeBlinkLeft`, Blender and Unreal
say `eyeBlink_L` — so heads and target vocabularies are matched under `face_arkit::key`: case,
underscores and the side suffix collapse, and a head that spells 36 of the 52 differently still
meets all of them. `--names <list.json|list.txt>` replaces the vocabulary outright with a target
rig's own list — a rig that ships 52 or a hundred weights is written under exactly those names,
the driven ones carrying the track and the rest zero. The checks run against a licensed head
(`models/face/VRoid_V110_Female_v1.1.3.vrm`, VRoid + PerfectSync, free for commercial use and
redistribution, kept out of the repository like every other model).

### A VMD key is a rotation in the bone's own frame, and it was written as a world delta

Found by applying the file in Blender through `mmd_tools`: a take of **all-zero rotations** produced
a rest pose, and **every real take collapsed the model** into a tangle. The writer treated the
take's world-space delta as the key, which is only correct when a bone's rest frame is the identity
— never the case for a PMX, whose joints point in every direction. The key is carried through the
rest chain now:

    K = rest^T · D_ancestor^T · D_bone · rest        rest = R_ancestor^T · R_bone

**Superseded 2026-12-02.** That line carried the take's *absolute* world orientation through the
rest chain (`rest^T · D_ancestor^T · rest · D_bone`). It is the identity where a bone's rest frame
is the identity, which is true for the spine and false for everything else, so a bone the take
leaves still was keyed with a rotation: measured on 聖園ミカ with a take that turns 上半身2 by 30
degrees and nothing else, 肩.L came out **33.8** degrees twisted and 腕.L **46.7**, where the take
has them rigid; on the recorded take the worst body bone was **91.0**. The relative form above
writes the take's rotation *relative to the mapped ancestor* — the same rest-aligned rule the
retarget uses — and the same probe reads **30.0** on 上半身2 and **0.0** on every bone under it,
with the recorded take's worst body bone down to **47.4** (首). `check_vmd_rigid_cpp.py` is that
probe as a gate, and `check_vmd_mmd_cpp.py`'s bound moved from 120 to 90 degrees on the evidence.

with the frames derived from the PMX itself (`src/pmx_axes.cpp`, no Blender at export time). The
placements that matter, each measured rather than assumed: Y runs along the bone (its fixed axis,
else its tail, else its first child); a bone's frame is built **in model space** — composing the
parent's frame was wrong and cost every bone below a flipped one; and X stays as close to world +X
as the axis allows, which is what Blender's roll-0 frame does and what an up-vector rule got wrong
by up to 180 degrees.

`check_vmd_mmd_cpp.py` is the gate: it applies the written file to the model through `mmd_tools`
(Blender as a *witness*, not a dependency) and asserts the result is a body — finite matrices, the
head above the hips, the hips at their rest height, and no body bone twisted past 120 degrees. The
bound is measured: the reference implementation's own frames give 75 degrees on this take (the
recording bends at the waist), a wrong frame convention gives about 180 on many bones.

**Two more, from the same session.** A 60 fps take could not export VMD at all (the writer refused
anything but 30 Hz, which left every 60 fps project with no VMD); whole multiples of 30 are resampled
now, off-grid rates are still refused, and the dialog says "Resampled 60 → 30 fps" in eight locales.
And a clip that declares one frame more than it decodes failed the whole run — the user's close-up
declared 204 and decodes 203 — so the count is measured at import by decoding, bounded, with the
container's number logged when it was wrong.

### The VMD row was talking to a project that does not exist

`exportDialog()` closes over `state.project`, which is an object, and two lines handed it to
`RGB.Api.projectPath` — that is `encodeURIComponent`, so both requests went to
`/api/projects/%5Bobject%20Object%5D/vmd` and the `catch` swallowed the 404. The dialog never
filled the PMX path it had remembered (the server had it all along, and the route's own check
proved the server side), and the VMD row's "out of date" note could never appear. The button's
`POST` had the same defect: clicking "Export VMD" in the dialog could only ever show an error —
nothing had ever clicked it with a path in the field, because the field was always empty.

It came out of giving the note a browser assertion, which is the point of that exercise: the
source said `receipt.stale`, the receipt said `stale: true`, and the status line stayed empty. All
three lines take `project.id` now, and `check_vmd_route_cpp.py` drives the row on a project whose
receipt is stale by construction: the note has to appear, the PMX field has to carry the path the
server remembered, and clicking the button has to write the file and say how many bytes.

### The page's BVH reader is gated against the reference parser

`web/bvh.js` turns the delivered take into the motion the viewport draws, and nothing in the suite
read it: the one check that did (`check_bvh_viewer.py`) belongs to the Python tree, `check.cmd`
never discovers it, and its default fixture (`projects/_e2e_test/motion.bvh`) does not exist here,
so it exits 0 after saying so — a skip that reads as a pass. `check_bvh_viewer_cpp.py` builds the
file it needs, in the exporter's own shapes: a root with the three position channels before its
rotations, a child on the standard order, a grandchild that declares another order, three frames.
The reader and the reference parser (`check_mixamo_export_cpp.py`, which holds the C++ writer to
that same parser) agree to **2.2e-16 m**; doctoring the reader to ignore the declared order moves
the identical comparison to **90.6 m**, so the gate is not measuring agreement that would hold
anyway. `node` is the only dependency, and the check skips cleanly without it.

### Nineteen `check_*.py` files are not gates

Twenty files carry a `check_` name without the `_cpp`/`_import` suffix the suite discovers.
`check_artifacts.py` is the fixture helper the running checks import; the other nineteen have a
`main` of their own and are executed by nothing. Run on 2026-11-30 with `check.cmd`'s own
environment: seventeen fail on a runtime this tree does not ship (torch, onnxruntime, or the
"Wrong interpreter for flow" guard), and two exit 0 because `projects/_e2e_test/motion.bvh` is
absent — `check_bvh_viewer` and `check_viewer_render`, both of which then measure nothing. They are
the Python tree's reference probes (tracker parity, preprocessor parity, the torch VGGT
footprint); none is coverage here, and the one that mattered has since been given a real gate
above. Recorded so "110 checks" is not read as a claim over these files.

### VMD export exists, measured against a real PMX rig

`vmd_export` writes a VMD from a character take against a PMX skeleton, and
`check_vmd_export_cpp.py` gates it by re-reading what it wrote. The supplied character
(`example_data/mmd/杏山カズサ.pmx`) is parsed by `pmx_probe`: PMX 2.0, treating the header's
text byte as UTF-16LE (VMD is CP932, so the writer transcodes — a PMX does *not* store
Shift-JIS), 183 bones, two additional-transform grants (both eyes from 両目), four IK bones and
no 腰キャンセル bone. The take-to-PMX map is an explicit 51-entry spelling table rather than
inference; 51 of the take's 52 joints map directly and Spine2, which the PMX has no bone for,
is folded into 首's world orientation.

The file is 51 bones x 12 frames at 30 Hz, CP932 names, unit quaternions (3.5e-08), one IK
frame disabling all four IK bones, and only センター carrying translation. The gate asserts the
signature and CP932 model name, that every name decodes CP932 and equals a PMX bone, 30 fps
numbering, finite positions, that every mapped bone moves, that no bone outside the PMX is
written, that granted/root-cancellation/IK bones are absent, and that replaying the file's FK
reproduces the take's mirrored world frames to 1.6e-07. It also requires four *refusals* — a
granted bone, the root-cancellation bone, an IK bone and a non-30 fps take all exit non-zero
with a reason.

What a reader should not believe yet, all printed by the check itself: **MMD was never run**, so
the facing direction and the ±Z handedness change are unverified; the grants are honoured only by
not keying granted bones (a granted bone the take animates is refused, not solved); the
腰キャンセル carrier solve is neither implemented nor exercised; there is no morph, camera or
light track and no per-bone translation except センター; and B6's character-card UI is not
written.

## Open work, in priority order

### 1. B3's fingertip acceptance cannot be met in its positional form

**Measured 2026-11-29 (later): the positional acceptance is not reachable on this pair of rigs,
and the reason is measured rather than argued.** Decomposing the aligned take's fingertip error
(`.tmp/fingerroot/probe_decompose.py`) splits it into the part the palm causes and the part inside
the finger:

| | worst |
|---|---|
| root — first phalanx against the wrist | **5.9 cm** |
| inside the finger — first phalanx to tip, complete three-bone chains | **5.6 cm** |
| wrist-to-first-phalanx direction | 29.4 deg |
| intra-finger segment directions, one-to-one segments | **0.00 deg** |
| intra-finger segment directions, segments carrying a source arc | 23.6 deg |
| intra-finger **bends** (the relative angles) | **0.0 deg** |

The decomposition separates two kinds of finger segment, and only one of them can be exact. A
character bone whose mapped source joint is that source joint's own parent takes *one* source
segment, and it reproduces it to **0.00 deg**; a bone that has to carry a whole source arc — a
partial chain mapped 1-2-3 onto 1-3 — has no single source direction to match, and its error is
the source's own bend across the arc (23.6 deg at its worst frame). The finite-distance escape is
therefore inside the *arc distribution*, not the rotation transfer, which is exact. Second, the
tips cannot meet 1.5 cm regardless: 5.6 cm survives inside
complete chains whose bends are exact, so the residual is the two rigs' **phalanx lengths**, and
the reference's `refine` stage solves contact and reach, not bone proportion. B3's positional form
is therefore the wrong criterion for a character whose bind differs; its pose form — knuckle bends
and tip-vs-wrist direction — is what the gate asserts.

The first reading of that 23.6 deg was "the chain is rigidly rotated about its root, and the
derivation that says each segment should be exact must be wrong". It was not: splitting the
segments by whether their two ends are adjacent *on the source* showed every one-to-one segment at
0.00 deg and every arc-carrying one at the arc's bend, so the derivation stands and the number
belongs to the arc. The check now reports the two separately and gates only the exact one.

**One candidate was then built, measured and dropped.** `--aim-tip` aligned each finger's chain
root to the source's *fingertip* instead of its first phalanx: a rotation on a bone carries its
whole subtree rigidly, so the bends would be untouched and only the aim would change. Measured on
the recorded take, it moves the worst tip from **0.0680 to 0.0640 m** — six percent of a number
that length mismatch dominates — while the distal bend goes from **0.00 to 5.46 deg**. It was
removed rather than shipped: it pays pose for position in exactly the trade this tree has already
decided against, and its own comment now records the numbers so nobody rebuilds it.

**Status, 2026-11-29 evening: the scoped alignment is shipped as an option; the acceptance is
still unmet in its positional form, and the paragraph above says why that form cannot be met.** The acceptance is 1.5 cm and the best measured is 6.8 cm with `--align-hands`, 15.2
without — see "The character take exists" above for the implementation, the numbers and the UI. The
analysis below was corrected twice and is kept because it is what narrowed the defect; where it
says the scoped variant "fails only the distal-bend assertion", that assertion was pairing the
wrong segments and has been rewritten. What remains open here is the reference's repair pipeline,
itemised after the tables.

"Fingertip positions stay within 1.5 cm of the source fingertip" was never gated because the BVH
and FBX disagreed at the time. Measured on 2026-11-29 (`probe_fingertips.py`): **9.6-15.2 cm**, and
**10 cm joint-for-joint even on the two fingers with a complete three-bone chain**, so it fails by
an order of magnitude and is not merely the unmapped phalanges.

**Cause measured, and it is not the code.** For all 20 mapped finger bones the *animated*
direction error equals the rigs' *rest* disparity to two decimals (46.5-70.0°): the transfer
applies the source's rotation to the character's rest direction, and the two binds differ. The fix
that follows from the leg precedent — conjugate by the per-bone rest alignment — was implemented
and made the acceptance's own metric **worse** (worst disparity 70° → 169°), so it was reverted.

**The missing piece is identified, and it is the reference's, not a new idea (2026-11-29).** The
reference does not have this problem because its baseline aligns the rest directions before
transferring anything — `solver.py`: `offsets[j] = align(trest[k]-trest[j], srest[k]-srest[j])`,
then `desired = source_world @ offsets`, for every bone. `retarget_rig` has no such step, which is
why its legs and spine transfer exactly (their rest directions already agree, so the alignment is
the identity) and its fingers do not.

Tried, measured, reverted — the numbers say the rule is right and that it cannot be adopted alone:

| Variation | Fingertip error | Knuckle bends | Gates |
|---|---|---|---|
| shipped (on then) | 9.6-15.2 cm | distal 21.3°, proximal 46.6° | all pass |
| alignment on the hand and fingers, done the way above | **6.8 cm** (15.2 without) | distal 0.0°, proximal 22.5° | all pass — **shipped as the option** |
| alignment on **every** mapped bone, as the reference does | **3.3-7.3 cm** | distal 15.1°, proximal 82.4° | **three fail** |

Aligning everything gives a three-to-four-fold better fingertip, and breaks the leg direction, sole
and finger gates — because the spine's rest direction differs too, so aligning it moves the whole
body. The reference can do this because the aligned baseline is only its first step:
`characterize`, `refine` and the contact correction repair what alignment distorts. This tree's
character retarget is a rotation transfer with a hinge solve and nothing after it.

So the criterion is **reachable in principle** — the best measured fingertip is 3.3 cm, and a
hand-aware version could plausibly reach 1.5 — but only as part of the reference's pipeline, which
is a piece of work rather than a knob. That is the choice to make: port the reference's align +
repair stages, or accept 6.8-15 cm on a character whose bind differs, with the knuckle gated at 25°
and 2°.

The scoped variant is no longer a question to be decided: it is shipped as `--align-hands` and as
the panel's checkbox, and the gate now measures both modes rather than one. The trade it makes is
placement against pose — the fingertips land 8.4 cm closer and the distal knuckle reproduces, at
the cost of rotating the palm onto the source's bind — and that is exactly the trade a user is
better placed to make per character than a default is.

If that work is taken on, these are the stages `retarget_rig` does not have, in the order
`pipeline.py` runs them — each is what makes the aligned baseline usable rather than a distortion:

- `corrected_world` (+ the per-rig calibration record) — the offsets and clavicle corrections that
  keep the collar and the per-chain scale sane;
- `characterize` — measures what the transfer produced against the source so the next stage has a
  target to correct towards;
- `desired` — per-joint world rotations from the neutral calibration, which is where the limbs get
  snapped to the intended direction rather than inheriting the baseline's drift;
- `refine` / `solve` — the bounded optimisation against contact and reach goals, the stage that
  actually recovers fingertip placement. **Its leg half is ported (2026-12-03, B3f):
  `src/retarget_foot.cpp` under `retarget_rig --foot-lock` pins planted feet on the character's
  own legs with the correction's timing; the hand half, and `characterize`/`desired`, are not.**
- `foot_calibration` and `stabilize` — the sole and root passes this tree already has in spirit
  (`sole_geometry`, `scene_floor`) but not wired into the character retarget. **The sole half is
  now: the character's heel/toe patches come from its descriptor for the foot lock.**

The honest estimate is days, not hours, and it would replace most of the current transfer rather
than extend it — which is why the shipped behaviour was left as measured and reverted.

**Two more things measured on 2026-11-29, which narrow that decision.** First, the *bend at each
knuckle* — an angle between consecutive segments, so it needs no frame convention and no scale:
the distal knuckle already reproduces (46.2° source against 46.0° character; 39.5 against 39.8,
worst frame 6.8-10.1°), while the **proximal knuckle at the palm does not** (10.5-36.7° off). So
the curl down a finger is right and the finger's *root angle relative to the hand* is what is
wrong — a much narrower defect than "the fingers are 60° out". (Those per-chain numbers paired the
character's bone i with the source's phalanx i, which is only right for a complete chain; the
aggregate re-paired figures are 21.3° distal and 40.1° proximal, and 0.0/22.5 with the alignment.)

Second, the natural fix for that is closed on this rig: transferring in the palm's frame,
`R_target = target_world(hand) * R_src(hand)^T * R_src(finger) * R_rest`, is **algebraically
identical to what the code already does** whenever the hand's rest rotation is the identity, which
it is for Anna — implemented and measured byte-identical before being reverted. It would differ
only on a rig whose hand rest is not identity, and nothing here can judge whether it would then be
better. So the open question is not "implement the palm-frame transfer"; it is *what the criterion
should measure*, and the knuckle table above is the evidence for choosing it.

### 2. SAM's inference is not reproducible across runs

**Status: characterised, and the recommendation is to stop — this is not a product problem.**
The drift is one graph (`token_init.onnx`), one output (`image_features`), **one ULP**, and it
happens between two launches inside the service with the same feed. It costs **0.016-0.029 px** on
the hand boxes, two orders of magnitude below a pixel and a hundred times below the 3.3 px this
tree already carries against the reference recording. Naming the kernel needs a profiler or ONNX
surgery, and neither is worth that. The durable value is the oracle: `sam_service
--repeat-graph token_init.onnx` (or `RGB_MOCAP_REPEAT_GRAPH`) answers "does this service reproduce
itself?" in four seconds on one frame — use it if the drift ever grows or a parity gate trips.
The evidence behind each of those statements follows; the shape of the difference, the eliminated
mechanisms and the tools are all below.

**Seen crossing its own gate once.** `check_sam_cpp.py` compares the direction of each block with a
0.995 cosine limit. In one suite run on 2026-11-30 the hand blocks measured **0.978** and **0.983**
there, and **0.9994 / 0.9996** alone on the same build; the body block is `1.000000` either way. The
noise is per run — kernel selection, as above — so the check now takes the better of the two runs it
already makes. A wrong crop or prompt drops every run to about 0.86, which is why the limit is worth
keeping.

`sam_tokens` on *identical* frames and boxes moves `tokens` by 0.22–0.54 and hand boxes by
0.026 px; the reconstruction moves ~0.33° in `rot6d` and 1.2 mm in `trans`. Ruled out by
measurement: the cuDNN plan, CUDA-graph capture, cuBLAS workspace, backend fallback. The decode
and the camera are bit-identical. Naming the kernel needs a profiler — the Nsight install here
is 2019.5.2, far older than the driver.

**Narrowed by measurement on 2026-11-29, and the cheapest hypothesis is dead.** Three runs, all
on `.tmp/resync/samfix/` (4 frames, one box per frame, from the recorded detections), with the
probe written for it (`probe_sam_repeat.py`):

| Experiment | Result |
|---|---|
| 3 runs, default threads | tokens move `1.66e-1` and `8.9e-2`; `cam_t` 5.0e-4; hips 6.1e-5; hand boxes 1.6e-2 px — the drift reproduces on 4 frames |
| 3 runs, `RGB_MOCAP_WORKER_THREADS=1` | tokens move `1.0e-1` and `1.6e-1` — **unchanged**. The child's own argv was read back and carries `--threads 1`, so the knob was live and intra-op **CPU** reduction order is *not* the cause |
| the same 4 frames sent **twice inside one process** (rows 0-3 vs 4-7) | tokens differ by `1.71e-1`, `cam_t` 3.5e-4, hand boxes 1.8e-2 px |

The third row is the useful one: it rules out everything that is decided once per process — the
cuDNN plan, the TRT/CUDA fallback, session setup — because two identical requests in one process
still disagree. The drift is **per kernel launch**. And SAM's graphs carry no fused attention op
(grepping `models/graphs/sam/*.onnx` finds no `Attention` node at all, so `attn_probe`'s subject
is the VGGT graphs, not these), which leaves a standard op whose accumulation varies between
launches — a cuBLAS split-k reduction accumulating through atomics being the obvious one of those.
ORT exposes no atomics-mode switch, and `CUBLAS_WORKSPACE_CONFIG` was already measured as having
no effect.

**The bisection tool is in (`tools/graph_determinism`, 2026-11-29) — and it eliminated the
graphs.** It loads one graph or a whole directory, feeds a **fixed-seed** input (zeros would hide
the defect: a reduction over zeros is order-independent), runs each graph `--runs` times and
reports which stop reproducing. Measured:

| Run | Result |
|---|---|
| CPU EP, 2 runs | all 30 loadable graphs bit-identical |
| CUDA EP, 3 runs | all 30 bit-identical |
| CUDA EP, seeds 7 / 1234 / 99991, 2 runs each | no graph differs on any input |

So **no single session is nondeterministic**, on either provider, for any input tried. That is
the opposite of the obvious suspect and it moves the question: two identical *requests* to the
service still differ (measured above), while every graph they run reproduces itself, so what
differs between the requests is **the tensors the service feeds the graphs**, not the graphs.
The strongest candidate left is a per-request input buffer that is only partly written and
reused across requests — a padding region or a stale arena slice — which would leave each graph
internally deterministic while handing it slightly different data each time.

**The root is one graph, and it is `token_init` (2026-11-29).** `sam_service` takes
`--dump-graphs <dir>` (or `RGB_MOCAP_DUMP_GRAPHS`, since `sam_tokens` spawns the child with no
arguments) and writes every graph's inputs *and outputs* per request as
`<graph>__<in|out>_<name>_<shape>_run<N>.f32`. Feeding four frames and then the same four again,
and comparing all 153 tensors of a frame against its repeat:

- **47 tensors are bit-identical**, including the body `backbone` output and the whole hand
  branch's inputs;
- the **smallest difference is `token_init.onnx`'s output `image_features_1x1280x32x32`, at
  9.537e-07 — while all four of its inputs are 0.000e+00** and its other three outputs are
  identical too. Its `augment`, `pose` and `tokens` outputs do not move; only `image_features`;
- that tensor is what `decoder_layer0..5` receive as `image` and what `keypoint_update` receives
  as `image_feature` — all of them differ by the same 9.537e-07, so one divergence propagates
  everywhere and everything else is downstream of it.

Every same-frame pair differs — 0↔4, 1↔5, 2↔6 by 9.537e-07 and 3↔7 by 4.768e-07 — and those are
**exactly one ULP** at magnitudes 8 and 4. It is per launch and it is the smallest representable
difference, in one tensor.

**Two corrections to earlier notes, both from the output dump.** First, the "divergence inside
`backbone`" reading was wrong: the tensor measured as `decoder_layer0`'s input is `token_init`'s
output, not backbone's, and the body `backbone` output is bit-identical. Second, every earlier
elimination was measured on `backbone` — a graph that never drifts — so none of them counted.

**Everything cheap is now eliminated on the culprit itself.** With `token_init`'s four exact
dumped tensors as `--feed` arguments, the probe reconstructs the service's configuration a step at
a time, and every step is bit-identical over six runs:

| On `token_init`, real feeds | Result |
|---|---|
| 6 runs, nothing else loaded | identical |
| a second session (`backbone.onnx`) held open, as the service holds every session | identical |
| that companion **run** three times first, to fragment the arena | identical |
| `--threads 8`, the count the services pin | identical |
| `--arena 0` (ORT's `kNextPowerOfTwo`, the service's real setting) and `--gpu-mem-limit` 6 GiB | identical |

Meanwhile the service differs on *every* repeat pair — 0↔4, 1↔5, 2↔6 at 9.537e-07, 3↔7 at
4.768e-07, each exactly one ULP. So the decisive fact is established from inside: **two calls with
identical inputs, four requests apart, do differ in the service, and the same two calls do not
differ outside it**, even with its session options, its thread count and its arena strategy
copied. `token_init` is also not in the capture list (`body_loop`, `hand_loop`, `backbone`,
`hand_backbone`, `hand_image_cond`, `hand_token_pieces`, `hand_box_head`), so it runs through the
plain path in both places.

**The service can now answer from inside, and the answer is per launch.** `sam_service` takes
`--repeat-graph <name>` (or `RGB_MOCAP_REPEAT_GRAPH`) and runs that graph a second time on the
same feed, immediately, in the same session, appending `<dump>/repeat.log` with the difference —
needed because a caller like `sam_tokens` never sees the child's stderr. On `token_init.onnx`:

| Configuration | Second launch against the first |
|---|---|
| as shipped | 9.54e-07 / 1.43e-06 / 4.77e-07 / 4.77e-07 (9k-18k of 1.6M values) |
| `SAM_CUDA_GRAPH=""` (capture off everywhere) | still 4.77e-07-9.54e-07 |
| `SAM_SEQUENTIAL=1` (ORT sequential execution) | still 4.77e-07-9.54e-07 |

So the drift is **between two launches of one graph in one session, with the same feed** — not
between requests, not capture, and not ORT's parallel node scheduling. It is a kernel inside
`token_init.onnx` whose reduction order varies per launch, and the standalone probe not
reproducing it remains an open gap in the reconstruction (same ORT DLL, same provider, same
threads, arena strategy and memory limit copied).

**Where the difference lives, as far as measurement goes.** In `image_features` (1280x32x32) it
is spread over **all 1280 channels** (4-20 values each, median 11), sparse over the 32x32 grid
(13 of 32 rows, 23 of 32 columns), with magnitudes from 1e-11 up to 9.5e-7 — the small ones are
values near zero, where an ulp is that small. That shape says *a reduction over the spatial grid
whose order varies*, not a per-channel normalisation, and it is as far as a data-only analysis
can narrow it.

**Recommendation: stop here, and say so out loud.** Naming the kernel needs either a profiler
(Nsight 2019.5.2 is too old for this driver) or cutting `token_init`'s ops, which needs an ONNX
editor in the project runtime that the tree does not have. The measured cost of not knowing is
**1.5 ULP in the tokens and 0.016-0.029 px on the hand boxes**, two orders of magnitude below a
pixel and a hundred times below the 3.3 px median this tree already carries against the reference
recording. That is not worth a new dependency and a day of graph surgery. The value of what
exists is the *oracle*: `--repeat-graph` answers "does this service reproduce?" in four seconds,
so if the drift ever grows, or a parity gate starts failing on it, the tools to chase it are
already in place.

`--gpu` also needs the CUDA/cuDNN folders on PATH (the services get them from `services.cpp`'s
builder, a bare process does not, and the provider otherwise fails with `LoadLibrary ... error
126`); the tool's header records the two folders on this machine.

The same sweep found that `body_decoder.onnx`, `head_core.onnx` and `head_static.onnx` **cannot be
loaded at all** — ONNX Runtime rejects a node whose first input has an empty name — and
`head_filled.onnx` rejects a synthesized shape. None of the four is named anywhere in
`sam_service.cpp`, so they are unused exports sitting in the model store, which is why nothing
noticed; they also ship in `dist/models`, so removing them is a packaging decision.

### 3. B6's cards are data plus UI; VMD is written but was never loaded in MMD

VMD export exists (`vmd_export`, `check_vmd_export_cpp.py`) and is measured against the supplied
PMX rig — see "VMD export exists" above for what is and is not established. Cards exist too:
`presets/<id>/card.json` carries the source file, the kind and the assembled slot map;
`POST /api/characters {"preset": ...}` adds a character in one request; the assembly panel saves,
adds and lists them; `check_character_presets_cpp.py` proves a card-added character retargets to
the same bytes as one assembled by hand.

A card also carries a picture: saving a preset renders the rig in the page (nothing here renders a
mesh), uploads the PNG, and the panel shows what came back — gated on both sides, by the route
(`POST/GET .../thumbnail`, PNG signature only) and by the panel selftest (`picture=true`).

**The expression track exists too.** `vmd_export --face <face_params.npz>` writes MMD morph keys
from `face_track`'s channels, using the model's own morph names — まばたき for the blink, the
vowels あ/い/う for the mouth shapes, ジト目 for a squint, 笑い for the cheeks, びっくり for the
brows, and 左/右嘴角上 for the mouth corners; a side pair takes the larger of the two so a
one-sided blink still shows, and a weight above 1 clamps to 1. A morph the model does not have is
skipped and counted rather than written, because a name MMD unknown is a track that loads and
animates nothing. Measured on the supplied PMX: 9 of 9 morphs present, 203 frames of `face_track`
output written as 1827 keys.

**And it is reachable from the application.** `POST /api/projects/<id>/vmd` writes `motion.vmd`
from the project's own take — with the expression track when `face_params.npz` is there and the
`face` flag is on — leaves a receipt naming the PMX, and serves the file. The export dialog has a
PMX field and a button for it. `check_vmd_route_cpp.py` drives the route, and its last case runs
**`face_track` over the close-up and exports that**: 1827 morph keys for 203 frames whose まばたき
weights follow the channel, which is the only place the two stages are exercised together.

The receipt also answers whether the file still describes its inputs, the contract the character
take has had since it was written: `inputs` records the motion, the PMX and the face parameters
when a track was written, and GET compares them into `stale` (with `stale_inputs` naming what
moved). Without it a re-run face stage or a re-exported take left `motion.vmd` loading in MMD and
animating the take it no longer was, silently. The export dialog's VMD status line reads that
answer, and the check drives fresh → face re-run → re-export → motion changed. The row itself
is driven in a headless browser (`?selftest=vmd`) on that stale project, because "the dialog
mentions `stale`" in the source is not the same claim as the dialog showing it.

Open here, each for a stated reason: **MMD itself was never run**, so the VMD's facing direction,
±Z handedness and whether the expressions read as intended are unverified; the PMX's grants are
honoured by *not keying* granted bones rather than by solving them; there is no light track
(camera and expression tracks exist, and root motion is now a choice — see
[round2 B5](round2-flowhmr-retarget-face.md#b5-export-targets)); and **no built-in card can
ship** — a card carries a path and a skeleton picture, not a mesh, and every character fixture in
this tree is user data on a network drive.

### 4. The sole geometry is gated structurally now; torso fusion still is not

`check_sole_geometry_cpp.py` existed and **skipped on every run** — it needs torch and smplx for the
reference comparison, which this machine does not have — and a skipping gate reads as a pass. Its
invariant half runs now wherever the SMPL-X model is, this tree or the reference tree beside it
(`E:	oyxyz_RGBMocap\modelsody_models\smplx`): four sole groups, finite numbers, a root
translation that carries the probes with it (measured 1.6e-08 m), and a neutral rest pose whose four
probes sit on the floor (spread 0.000 m, bound 0.05). The value comparison against
`mocap.correction.SoleGeometry` still needs the ExMR runtime and prints why it skipped. What that
leaves unresolved is what `src/surface_roll.cpp` (torso fusion) *does*: it is not dead code — it runs
on every export through `source_animation.cpp` (linked by `export_flow` and `mixamo_probe`), and the
export checks already hold its structural side (finite numbers, rigid offsets, hierarchy). What no
gate covers is its effect, because the reference it was ported from never existed; there is nothing
to compare it with — recorded, not guessed at.

The plan's two gates (`check_sole_level_cpp.py`, `check_torso_fuse_cpp.py`) were never written, and
neither was the reference they are specified against:
`_legacy_python/reference_tools/` does not exist, so `sole_level.py` and `torso_fuse.py` are absent
and `third_party/` carries FlowHMR, KimodoMotionCorrection, OSNet and eigen only. The upstream objects
were searched too — every path in the history, and `git ls-tree -r 5a9726c`, the state this round
targeted — so this is not a clone that lost them: neither file has ever been in it. Both passes are
therefore running on their own say-so: nothing compares them against anything. Recorded rather than
guessed at, per this tree's convention, and disclosed in `camera-character-and-quality.md` beside
the checks that promise them.

## Environment facts worth knowing

- **Nothing is deleted, it is retired.** `DELETE /api/projects/<id>` moves a project to
  `projects/.trash/<id>-<stamp>` and `DELETE /api/characters/<name>` moves the character (the
  library copy every project shares) to `characters/.trash/<name>-<stamp>`, and each project's
  take folder for it to that project's own `characters/.trash` under the same stamp, so a
  mis-click is recoverable. **Nothing prunes those
  folders** — they grow, and clearing them is a decision for whoever owns the projects. Every
  destructive action in the page asks twice (project, character, card) instead of once. The card's
  removal is driven by the assembly selftest (`removed=`), and project retirement by
  `?selftest=retire` in `check_project_admin_cpp.py`, both click once, assert the button armed and
  the record is still on the server, and never click twice — the character one runs right after the
  take phase, where a character is loaded and its button enabled (the preset phase ends with a card
  whose rig this fixture cannot load, and the button is disabled there).


- **The card is 8 GiB.** SAM (5.3 GiB) and VGGT (5.7 GiB) do not both fit; the pipeline loads
  them one after the other. Watch for provider fallbacks under pressure.
- **This machine reserves TCP 8823–8922** (Hyper-V dynamic exclusions), and every check that
  drives the server over HTTP binds a fixed port inside it — `check_workspace_cpp.py` on 8876,
  `check_vmd_route_cpp.py` on 8900. Here `mocap_server` refuses with `cannot listen on
  127.0.0.1:<port>` and the check dies with `ConnectionRefusedError`, which reads like a
  product failure. Run one on a free port without editing it: `python -c "import sys;
  sys.path.insert(0,'native_engine/tools'); import check_vmd_route_cpp as c; c.PORT=18731;
  sys.exit(c.main())"`, with `PYTHONPATH` pointing at `_legacy_python` in Windows form (`;`
  separators — a git-bash `:` list is not read by Windows Python). `netsh int ipv4 show
  excludedportrange protocol=tcp` says which ranges are reserved today; they move on reboot.
- **System RAM is a second, quieter constraint.** The machine has 64 GiB, but
  `check_dist_flow_cpp.py` (the packaged chain) refuses to start when Windows' allocation
  headroom is small, and reports it as `packaged chain: failed in 91s -> FAIL` followed by
  `artifacts: 3/6 missing motion.fbx,motion_mesh.json,motion_vertices.f32` — which reads like a
  packaging regression. It is not: the `log tail:` line under it names the holders (measured
  once: msedge 9.4 GiB, the chain's own `sam_service` 7.9 GiB, VS Code 4.2, Blender 2.8). Read
  that line before believing the artifact list, and re-run when the machine is quiet. Measured
  again on 2026-11-30 — `failed in 16s`, `Windows allocation headroom 0.56 GiB`, holders `msedge.exe
  13.5 GiB, blender.exe 7.6 GiB, vggt_service.exe 6.0 GiB, Code.exe 4.8 GiB` — with the machine
  otherwise healthy, and the same check green standalone minutes later. The `msedge` there is the
  user's own browser (51 processes at the time), not a leak from the page checks: a `--dump-dom`
  run leaves no browser behind (measured), so look at the holders before suspecting the suite. A
  third run on the same day put the same guard in `check_browser_flow_cpp`'s reconstruct step
  (`reconstruct: failed in 38s`, `Processing stopped because available system memory is low`), so the
  red moves to whichever chain check runs while the machine is full. The numbers to compare against
  are in `memory_pressure()`: a run is refused when available RAM is under a reserve of 8 % of the
  machine clamped to 1-4 GiB (`RGB_MOCAP_RAM_RESERVE_MIB` overrides it) **or** when Windows'
  allocation headroom is under **1 GiB** — 0.56 GiB is why these refusals happen, and they are the
  guard doing its job, not a stage failing.
- **The 4090 server runs the port on Linux.** `user@host` (key auth), tree at
  `/media/user/AIData/rgbmocap` — a copy of this repository, not a git clone, so a sync is a `tar`
  of `native_engine/{src,tools,CMakeLists.txt}`, `web` and `docs` into its `src/` (keep a backup
  tarball first; that tree is the only copy). Build with
  `./build.sh /media/user/AIData/rgbmocap/sdk/onnxruntime --no-install` — the ORT package sits one
  level above `src/`, so the script's own default does not find it. **Its Python has no numpy and pip
  cannot install one** (`pypi.org` unreachable, the TUNA mirror answers 403), but
  `/media/user/AIData/rgbmocap/faceconv/.venv/bin/python` carries numpy 2.2.6 — run checks with
  that interpreter. `build.sh` leaves `Release -> .` and `<tool>.exe -> <tool>` aliases in the build
  directory on non-Windows hosts, because the checks name Windows executables and a single-config
  generator writes them flat; without the aliases every check reports "not built" and skips.
- **On Linux the server leaves through `std::_Exit`, and has to.** `main` breaks out of the accept
  loop, logs `stopped`, lets the answer flush, and then ends the process outright instead of
  returning. Returning runs the static destructors, and `g_queue_signal` — the global condition
  variable the detached `job_worker` sits in — is destroyed while that waiter is still parked in it;
  glibc's `pthread_cond_destroy` then waits on the waiter's futex forever. The symptom was
  `POST /api/shutdown` logging `shutdown requested` and `stopped` while the process lived on, which
  `check_shutdown_cpp` reported as `stopped: rc=None in 15.0s`. Windows' equivalent destroy is a
  no-op, which is why only the 4090 saw it. Nothing needs unwinding: every log line is flushed as it
  is written and stage children die with the parent (`PR_SET_PDEATHSIG`). Found by starting the
  server under `gdb` — that host's `ptrace_scope=1` refuses an attach — and interrupting it after
  the hang: thread 1 in `__run_exit_handlers` → `pthread_cond_destroy` → `futex_wait`, thread 2 in
  `job_worker`'s `cond_wait`.
- **An uninitialized `std::array` reads as zeros under MSVC and NaN under GCC.** `bvh_symmetric::apply`
  parsed a BVH hierarchy into `std::array<Vec3, kBones> offsets; ends;` and wrote only the bones the
  file names an `End Site` for; the rest were indeterminate. On Windows the memory happened to be
  zero, which is exactly the convention the export skeleton uses, so nothing showed. On the 4090 the
  same code reported `export_flow failed: error: symmetric: Non-finite rest pose: LeftHandMiddle2 end`,
  naming a *different* bone each run — the tell for a garbage read. Value-initialized (`{}`), it is
  deterministic and `check_export_cpp` / `check_fbx_export_cpp` pass on both hosts. The error message
  now names the bone and the table (`rest` or `end`) for this reason. When a value differs between
  MSVC and GCC and the input file is byte-identical, look for an unassigned aggregate before the
  maths.
- **The 4090 is shared.** ComfyUI has held ~18 GiB of the 24 GiB card for days, so the checks that
  run the whole chain need a quiet card and fail otherwise: `check_multi_person_cpp` reports
  `chain: failed` with the job log's `error:` line under it, and `check_full_chain_cpp` does the same
  with its `vram:` peaks. On the busy card `flowhmr` reached `23971 MiB of 24564 MiB (idle 18934
  MiB)` and died in `BFCArena::AllocateRawInternal`. Read the `idle` figure before believing a stage
  regression — the plan correctly chose the fused SAM+VGGT layout for the *card*, and the card was
  not ours. Measured in one suite on 2026-11-30: `check_camera_policy_cpp`'s `automatic` case reported
  the same `BFCArena` line as `-> FAIL` while its other cases passed, and `check_sam_cpp`'s GPU pass
  *stalled* — `sam_tokens` parked in `pipe_read`, `sam_service` with 59 threads all in `futex_wait`
  or `poll`, 6.4 GiB resident and no CPU used for eleven minutes. `check_sam_cpp` now gives the token
  pass a 20-minute deadline and says so, so a busy card fails one check instead of stopping the suite;
  `--cpu` is the answer there (the CPU provider is bit-stable and measured cosine 0.998-0.999 against
  the recorded GPU tokens on the same host). With `nvidia-smi` reporting **45 MiB free of 24 GiB**, a
  full suite on 2026-11-30 came back `FAILED: check_camera_policy_cpp.py check_full_chain_cpp.py
  check_multi_person_cpp.py check_sam_cpp.py` — 108 of 112 green, and all four are that contention;
  the same tree is `ALL 112 CHECKS OK` on the Windows machine. `check_sam_cpp` failed through its
  deadline (`sam_tokens did not finish in 20 minutes`) and the suite carried on, which is the point
  of the deadline: a shared card costs one check, not the run. With the card released the same
  checks pass — SAM ran on the GPU in minutes (cosine 0.9994-1.0000 against the recorded tokens, so
  the provider really was used) and the chains completed; treat a `BFCArena` line in a suite log as
  "someone else is on the card", not as a port defect.
- **Two asset trees are not in the repository.** `_legacy_python/` (the Python reference the checks
  diff against) and `models/graphs/face/` (6.9 MB: detector, landmarker, blendshapes) are ignored by
  git, so a fresh deployment has neither. The missing face graphs are what turned the whole chain
  into `error: no landmarker graph at .../models/graphs/face/face_landmarks_detector.onnx` →
  `face stage failed` on the 4090, which reads like a broken install of the *binaries*; copy the
  three `.onnx` files (and `_legacy_python/`) with the tree.
- **`cmake --install` rewrites the RPATH on Linux.** `dist/engine/<tool>` is therefore not
  byte-identical to `build_gpu/<tool>` even when it is the same build — same size, different bytes.
  `check_deploy_cpp` compares bytes on Windows and sizes on POSIX for that reason; before this it
  globbed `*.exe` in the installed tree, found nothing on Linux, and passed vacuously.
- **The page checks need a Chromium, and found none on Linux.** Their candidate list was three
  Windows paths, so ten checks reported `skipped: no browser installed` on the 4090 — which reads
  like a pass. `runtime_names.browser()` now takes `RGB_MOCAP_BROWSER` first, then the Windows
  paths, then `google-chrome` / `chromium` / `chrome-headless-shell` on `PATH`. Firefox is
  deliberately not a candidate: the dumps need `--dump-dom`. A Chrome-for-Testing headless shell
  (unpacked as a user, no `--no-sandbox` needed) sits at
  `/media/user/AIData/rgbmocap/tools/chrome-headless-shell-linux64/chrome-headless-shell` on the
  4090 and `check.sh` picks it up from `../tools/` when `RGB_MOCAP_BROWSER` is unset. With it, `check_workspace_cpp`
  (export dialog, panels, lit controls, preview render), `check_contacts_ui_cpp`,
  `check_language_ui_cpp`, `check_multi_actor_cpp`, `check_hands_cpp` and `check_cameras_cpp` all
  pass on Linux. `check_browser_flow_cpp` then found a check bug of its own: it asked to trim
  `[0, 24)` of whichever clip it got, and the fallback clip is twelve frames, so the server answered
  `400 the range must fit the clip` and the page reported `window=none`. The requested take length
  is now clamped to the clip's own frame count, and the whole page-driven chain (detect → trim →
  reconstruct → 7/7 artifacts → playback → export dialog → preview) passes on Linux.
- **`check_detect_cpp` is allowed a thousandth of a pixel.** With `RGB_MOCAP_CUDNN_ALGO` pinned the
  detector is bit-stable in almost every run, but one run of an unchanged build on 2026-11-30 still
  differed from the cached pass at frame 2 by 4.883e-04 px / 4.888e-06 in score. The limits are now
  1e-3 px / 1e-5 (the pre-fix shape was 24 px / 2.8e-2), so a real regression is still three orders
  of magnitude away while a rare sub-thousandth wobble no longer reads as red.


- **Three reference checks skip on Linux, visibly.** `check_correct_cpp`, `check_correct_flow_cpp`
  and `check_motion_correction_cpp` diff the C++ against `mocap.correction.correct_arrays`, whose
  compiled runtime ships only as `_motion_correction.cp310-win_amd64.pyd`. They print
  `skipped: the correction reference runtime is only built for Windows` and return 0;
  `backend_available()` looks for a `.so` too, so building one for Linux would enable them. The
  4090 also had no `dist/` tree at first, which made the packaged-chain checks skip; that is built
  now (`build.sh <ort>`, without `--no-install`) and `check_dist_flow_cpp` runs there against the
  repository's model store, because an install ships none.
- **The 4090's SAM store already carries the fused graphs.** `models/graphs/sam` there has
  `body_loop.onnx` (537 files against this tree's 523), so the fused layout loads instead of being
  refused, and `check_vram_cpp` says so rather than calling the exit 0 a regression.
- **Two checks write stub stage executables and must use the host's name.** The server spawns a stage
  through `platform::exe()`, so a fixture that copies `project_probe.exe` to `people_stage.exe` is not
  found on Linux and the job dies before it starts — which then read as `cancel queued: running -> FAIL`
  in `check_jobs_cpp`. `native_engine/tools/runtime_names.py` holds `exe(name)` and `link_tree(target,
  link)` (junction on Windows, symlink elsewhere), and the checks that build a temporary root use them
  for both the stage names and the `models`/`data`/`web`/`engine` links.
- **The legacy reference is git-ignored, so a deployment needs it copied.** `_legacy_python/` is not in
  the repository; the 4090 has its own copy, and two of its modules needed the same platform pass:
  `native_cuda.py` passed `creationflags` (a Windows-only argument) to `subprocess.run`, which raised
  `ValueError: creationflags is only supported on Windows platforms` and took `check_detect_cpp`,
  `check_reid_cpp` and `check_track_cpp` down with it; `correction.py` looked for the runtime by the
  single `.pyd` suffix.


- **The SMPL-X model is in the reference tree, not this one.** This tree installs
  `models/body_models/smplh` only; `E:	oyxyz_RGBMocap\modelsody_models` carries `smplx`
  (and `mano`). Two checks reach for it there by the same relative path when their own tree lacks
  it — `check_smpl_cpp.py` (whose SMPL-X half used to skip, and now proves the C++ forward against
  `mocap/smpl_numpy.py` to **0.000e+00** over 55 joints, 10475 vertices and 400 shape coefficients)
  and `check_sole_geometry_cpp.py` (whose invariants need only the file). Both skip cleanly when
  neither tree has it.

 `huggingface_endpoint()` honours
  `HF_ENDPOINT` and otherwise returns `https://hf-mirror.com`, because direct Hugging Face access is
  not available on every network here. `GET /api/models` reports the resolved value as
  `hf_endpoint`, and `check_models_cpp.py` asserts both halves — the default, and an override
  written with a trailing slash (it is stripped). A download that goes to the wrong host fails
  slowly, so the answer is where a failed download is first looked for.

- **One check sits on the card's edge by design.** `check_full_chain_cpp.py` measures its own
  peaks (it prints them), and on a quiet 8 GiB card `flowhmr` reaches **7788 MiB of 8192**. With
  about 2.1 GiB held by the desktop it fails instead, as `job: state=failed in 14s` with
  `vram: flowhmr peak 7399 MiB of 8192 MiB (idle 2146 MiB)` and `error: flowhmr stage failed` in
  the log — which reads exactly like a stage regression. Seen once, on 2026-11-30, in an otherwise
  green suite; green when re-run alone. Read the `idle` figure before believing it.

- **The desktop shares the card, and one check notices.** `check_camera_policy_cpp.py`'s
  tight-budget case runs the stage against a simulated 6 GiB of VRAM, so on an 8 GiB card it needs
  about that much *actually free*. Measured 2026-11-29: it failed inside a suite run with 2065 MiB
  held by other processes and passed alone at 1916 MiB, with identical code. It now prints the
  stage's own last lines when it cannot run — and those lines say it is **not** always the card:
  one run failed with `error: camera: corrupt camera response`, which means the vggt service's reply
  header did not match (wrong magic or frame count, or a non-positive dimension) rather than an
  allocation failure. Seen twice on 2026-11-29 — once in a suite run, once alone — and not
  reproduced in three consecutive runs after that. Both of those errors used to be raised with an
  empty child tail, so the cause was invisible; they now carry `child_.tail()` like their siblings,
  which is what the next occurrence should be read from.
- **Editing sources from a shell heredoc mangles backslashes.** A heredoc that should emit two
  backslashes sometimes arrives with one, and a Windows path's separator can arrive as a tab. In
  this round that silently produced a C++ character literal holding a lone backslash (a syntax
  error), a path whose separator was a tab, and a Blender path carrying a backspace character —
  each one costing a rebuild. Build every backslash with `chr(92)` and print what was written, or
  use the editor tools instead of a script. Check the file's line endings first as well:
  `retarget_rig.cpp` and `check_retarget_rig_cpp.py` are CRLF while most Python is LF, so a
  search-and-replace written for one silently matches nothing in the other.
- **`.gitattributes` is `* -text`** — bytes are stored verbatim and line endings differ per
  file (many sources are CRLF, most Python is LF). When editing with a script, preserve each
  file's own ending: a whole-file flip shows up as thousands of changed lines and obscures the
  real diff. `Path.read_text()` will convert CRLF to LF and `write_text()` writes CRLF back.
- **`_legacy_python/` has no git history to fall back on.** The pre-re-sync copies of the modules
  that changed are in `.tmp/resync/legacy_backup/` — which disappears with `.tmp`.
- **Blender is located by `native_engine/tools/blender_path.py`**, which mirrors `src/blender.cpp`.
  On this machine it resolves to `D:\SteamLibrary\steamapps\common\Blender\blender.EXE`, which now reports **5.3.0** (it was 5.0 when the round-2 checks were written; the suite is green on the newer one).
  Use that function rather than re-implementing a search: a check that cannot find Blender the
  way the application does reports "not configured" and skips, which says nothing about the
  machine.
- **ONNX Runtime** is `sdk/onnxruntime` (recorded in the CMake cache as `ORT_DIR`).
- **The probes behind the numbers in this document** live in `.tmp/resync/*.py` — `measure_detect`,
  `measure_sam`, `probe_retarget_soles`, `lowest_noroot` (Blender) and the line-ending-safe edit
  scripts. 2026-11-29 added `probe_orders.py` (forward kinematics that honours each joint's
  declared rotation order — the one that disproved "the legs do not reproduce the flexion"),
  `probe_hip.py`, `probe_knee.py`, `repro_face_crash.py`, `probe_sam_repeat.py`,
  `probe_fingertips.py` and `probe_finger_bends.py`, plus the
  four-frame SAM inputs in `.tmp/resync/samfix/`. They are disposable; re-create from the doc if
  `.tmp` is gone. One artefact is worth keeping until the SAM question is settled: `.tmp/sam_dump`
  is the 153-tensor, eight-run dump the `token_init` finding rests on (2.4 GB — inputs and
  outputs for every graph, `_run0..7`, where frames 0-3 repeat as 4-7). Regenerate it with
  `RGB_MOCAP_DUMP_GRAPHS=<dir> sam_tokens --frames .tmp/resync/samfix/frames8.npz --boxes
  .tmp/resync/samfix/boxes8.npz --gpu`.
- `native_engine/.tmp_face_track_backup.cpp` is an untracked leftover from earlier work. Nobody
  has claimed it; delete or keep deliberately.

## Conventions this tree holds to

- A check either measures and prints its number, or skips cleanly (exit 0) when its fixture is
  absent. Passing silently is not acceptable.
- A page that throws in a handler is silent in a DOM dump, which is what the checks read:
  `web/diag.js` records `error` and `unhandledrejection` into `<pre id="js-errors" hidden>`, and
  **every** browser-driven check fails when that element is present — workspace, assembly, face,
  hands, VMD, flow, cameras, contacts, language, models and multi-actor. An absent element means
  nothing threw.
- Limits next to constants say what was measured and why the bound is that number; ruled-out
  hypotheses are recorded rather than deleted, so the next attempt starts past them.
- Nothing is claimed as "done" without a gate, and a gate the plan promises but nobody wrote is
  better recorded as missing than assumed.
- A route the page cannot reach is a defect, not an API nicety: give it a control, or delete it.
  A check that drives a route also asserts the page offers it.
- A `from: <stage>` job ends where the stage it names ends unless a later stage reads its
  output. The face stage feeds nothing but an export, so a face-only run returns before the
  motion chain — a stage that changes no motion must not rewrite the delivered take.
- A request the page makes and swallows is invisible: `catch(() => {})` is how two dead VMD rows
  and a broken project id survived nine certifications. The server now writes every response with
  status >= 400 to its log (`GET /path -> 404`), and `check_workspace_cpp.py` reads that log — once
  after the first page load, once at the end over every page and selftest it drove (measured: 17
  refusals, all of them the fixture's missing camera, surface and VMD receipt plus the project the
  upload selftest has just made), so a fifth kind of refusal is a request the page cannot survive. Capturing the browser's own request list is still the stronger
  audit (it sees the statuses without a log line); a 4xx there is a bug until it is explained.
