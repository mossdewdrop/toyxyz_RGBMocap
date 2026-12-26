# Camera export, character assembly and motion-quality passes

Design record and implementation plan for four workstreams. **Nothing here is
implemented yet**; the code follows this file once each milestone is approved.
**The schedule for B and D is superseded by
[round2-flowhmr-retarget-face.md](round2-flowhmr-retarget-face.md)** (2026-11-28
upstream baseline, Anna fixture); this file remains the design reference for their
data models, schemas and rules.
Pieces A and B adopt items 3 and 6 that [blender-export.md](blender-export.md)
already lists as missing, so the two documents must stay consistent. Piece D
deliberately diverges from upstream: upstream ships ARKit-52 capture with an
Unreal-only delivery path and no Blender target, while D's sinks are bones and
driver points so a Blender or game rig needs no blendshape preparation —
[D.0](#d0-the-parameter-layer-face_track) records why.

Provenance: the feature set below was chosen by comparing this engine against a
sibling Windows product (FlowHMR-Windows 0.3.6) that carries the same correction
module. Only features this tree lacks are in scope; everything that tree does
better but is already covered here (SAM chunking, sparse hands, adaptive batches,
query-batched attention) is out of scope.

- [Scope and sequencing](#scope-and-sequencing)
- [Cross-cutting rules](#cross-cutting-rules)
- [A. Camera track in FBX export](#a-camera-track-in-fbx-export)
- [B. Character assembly, fingers, presets, VRMA/GLB/NPZ](#b-character-assembly-fingers-presets-vrmaglb-npz)
- [C. Motion quality: sole levelling and torso composite](#c-motion-quality-sole-levelling-and-torso-composite)
- [D. Face: parameter layer, expression bones, driver points](#d-face-parameter-layer-expression-bones-and-driver-points)
- [Verification gates](#verification-gates)
- [Open decisions](#open-decisions)

---

## Scope and sequencing

| # | Piece | Ships as | Effort (est.) | Depends on |
|---|-------|----------|--------------:|------------|
| A | Camera track inside the exported FBX, behind a dialog checkbox | BVH/FBX export | 2–3 d | — |
| B1 | Character rig import + assembly UI + body-only mapping + presets + FBX on the user's rig | new export path | 10–14 d | Blender runtime (already required) |
| B2 | Finger mapping (30 joints), IK/FK control bones, mirroring, proportion matching | same | 5–8 d | B1 |
| B3 | VRMA, skinned GLB, NPZ export | new formats | 6–9 d | B1 (GLB writer), B2 for VRMA fingers |
| B4 | PMX / VRM import and VMD on a user PMX | same | 4–6 d | B1 + addon decision |
| C1 | Sole levelling before the anatomical solve | `correct` stage | 2–3 d | — |
| C2 | Torso composite (second checkpoint pass) | `flowhmr` chain | 5–8 d + conversion | base graphs |
| D0 | MediaPipe face landmarker converted to ONNX + the parameter layer (`face_track`) | new stage | 3–4 d | — |
| D1 | 22 expression bones appended to the skeleton in FBX/BVH | export | 3–5 d | D0 |
| D2 | Driver-point JSON + Blender import script | export | 2–3 d | D0 |
| D3 | MMD morph (expression) track in VMD | export | 1–2 d | D0 |

Recommended order: **A → C1 → D0 → D1 → D2 → B1 → B2 → B3 → C2 → B4**. A and C1 are
small and independent. D is the cheapest complete new feature (one converted
graph set, no model store, no target-side rig preparation) and shares nothing
with B, so it goes before the character work; B1 unblocks three later items; C2
is last because it needs a second converted checkpoint store and doubles
generation time.

---

## Cross-cutting rules

These apply to every piece below and are easy to get wrong.

**Where an option lives.** Per-project export options are one record in
`<project>/project.json` under `export`, read by
`read_export_settings()` (`native_engine/src/server.cpp:1967`), forwarded as
tool arguments by `export_arguments()` (`:1998`), validated and persisted by
`POST /api/projects/<id>/export` (`:3497`), and edited in the dialog built by
`web/workspace.js:942`. Correction options follow the same shape under
`correction` (`POST` route at `server.cpp:3773`,
`native_engine/src/correction_settings.h`). A new option means all five places,
plus the dialog's own `update_format()` enable/disable rules.

**Cache keys.** Stage fingerprints are a digest over the clip receipts **and**
the `flow_options`, `correction`, `export`, `person_frames` records
(`server.cpp:867-878`). Adding a field to one of those records therefore
invalidates the stage automatically — do not add a second mechanism, and do not
write an option into a record it does not belong to (e.g. never put a display
preference in `export`).

**Defaults.** Every new option defaults to the current behaviour so an existing
project exports byte-identically. The two exceptions are called out where they
occur (C1's strength, C2's off-by-default pass).

**Language boundary.** The engine stays C++; anything that needs `bpy` stays a
Python script executed *inside* Blender, shipped as data (`engine/*.py`), the way
`blend_export_scene.py` already works. The engine never gains a Python runtime.

**Localisation.** New dialog strings go into all eight `web/lang/*.js` files
(`de, en, es, fr, it, ja, ko, zh`). A missing key must not fall back to a raw id
in a shipped build.

**Checks.** Every piece gets a `native_engine/tools/check_<name>_cpp.py` that
`check.cmd` picks up automatically, comparing against the reference tree on
`PYTHONPATH` (`_legacy_python`). Where the reference has no counterpart (all of
A, and C1), the check vendors a small faithful transcription under
`_legacy_python/reference_tools/` and says so in its header, or verifies the
artifact independently (Blender round-trip). A property that no check covers is
not done.

---

## A. Camera track in FBX export

### What exists

The camera is already solved, persisted and consumed — just not by the FBX
writer.

| Piece | Where |
|---|---|
| Per-take track, Y-up world-to-camera `(T,4,4)` f32 plus `K` | `<project>/flow_camera.npz`, keys `camera_RT_yup`, `K` |
| Shared scene camera for placed casts | `resolve_scene_camera()` `server.cpp:926`, written as `scene_camera.json` by `write_scene_camera()` `:1022` |
| Consumer: the Blender bundle | `native_engine/tools/blend_bundle.cpp:585` reads the track, `:623` decides `bake_camera`, `:628` writes `camera.npy`; `--animate-camera` at `:430`, `--camera-scale` at `:434` |
| Blender scene script applies it | `blend_export_scene.py`, described in [blender-export.md](blender-export.md#scene-the-scripts-build) step 4–6 |
| Exporter that writes motion | `native_engine/tools/export_flow.cpp:700` calls `write_fbx()` |

The BVH and FBX writers carry no camera. `fbx_writer::Take`
(`native_engine/src/fbx_writer.h`) is skeleton + motion only.

### Design

`animate_camera` and `camera_translation_scale` become export options that apply
to **FBX only**. BVH has no camera concept; the dialog disables the checkbox for
BVH with the same "explain why it is disabled" pattern the Blender format uses
today. The Blender format keeps its own copy of these two options (it already
honours them) — one set of controls, shown for `fbx` or `blend`.

**Data flow.** `export_arguments()` appends `--camera <project>/flow_camera.npz`,
`--animate-camera 0|1`, `--camera-scale <f>` when the option is on. `export_flow`
loads the track through `artifacts::load_any` (the same code the bundle tool
uses, so the two paths cannot drift), validates the shape against the take, and
hands a `Camera` block to `fbx_writer::write`.

**Writer.** `fbx_writer::Take` gains an optional camera:

```cpp
struct Camera {
    bool present = false;
    int count = 0;            // frames, matches Take::count
    std::vector<double> frames; // count * 16, camera-to-world, row-major
    double focal_mm = 0.0;
    double film_mm = 36.0;    // horizontal aperture
    bool animated = false;    // false: one key at frame 0
    bool key_at_minus_one = false; // T-pose present: hold frame 0 at -1
};
```

Node layout in the file: one `Camera` node (`NodeAttribute::Camera`) parented to
the scene root, **not** to the armature, so a retargeted or replaced skeleton
never drags the camera. Properties: `Lcl Translation` `(3)`, `Lcl Rotation` `(3)`
as Euler XYZ degrees, `FocalLength` `(1)`, `FilmWidth`/`FilmHeight`,
`FilmAspectRatio`, `ApertureMode = FocalLength`, `NearPlane = 0.01`,
`FarPlane = 10000`. Keys are `LINEAR` at every frame; rotation keys are unwrapped
with the existing `fbx_writer::continuous_angles()` so an Euler triple never flips
between frames.

**Coordinates.** `flow_camera.npz` is OpenCV (+X right, +Y down, +Z forward) in a
Y-up world. An FBX/Maya camera looks down −Z with +Y up. So:

```
camera_to_world_rotation = R(RT)ᵀ * diag(1, -1, -1)
camera_translation       = -Rᵀ t                      // camera centre
```

This is the same `DIAG(1,-1,-1,1)` the Blender script applies on the right of
`world_to_camera.inverted()`, minus the Y-up→Z-up conversion Blender needs and
FBX does not. Do not write `world_to_camera` directly: it is the inverse and
would put the camera behind the actor.

**Intrinsics.** `lens_mm = K[0] * 36 / image_width`, matching the Blender script's
`lens = fx * 36 / width` with a 36 mm sensor. `K` is single-valued in today's
files (`blend_bundle.cpp` rejects anything it cannot read as one 3×3), so one key
at frame 0 is enough; if a future track carries `(T,9)`, key `FocalLength` per
frame instead and reject skewed intrinsics (`K[1] != 0`) exactly as the bundle
tool does. Lens shift / principal-point offset is **not** representable portably
between Maya, Blender and Unreal → dropped, documented in the dialog tooltip.

**Interaction with existing options.**

| Option | Effect on the camera |
|---|---|
| `place_at_origin` | Apply the same constant XZ offset the actor's first take received, so framing is preserved. Without this the actor moves and the camera does not. |
| `symmetric_rest` | None. Bone lengths change, the world does not. |
| `tpose` | One extra key at frame −1 equal to frame 0 (the reference pose is animation, not a bind pose). |
| `scene` (cast) | Use the shared static scene camera (`resolve_scene_camera`), one key, `animated = false`. Cast FBX files are one per person, so each carries the same static node. |
| multi-person, no cast | Each person's FBX carries the take's tracked camera. |

**Static camera.** When `animate_camera` is on but the track never leaves its
first transform, still write the node — a fixed camera is useful — with one key.
This mirrors `bake_camera = animate && moving` in the bundle tool, except that
the FBX keeps the node so the file frames correctly on import.

### API and UI

- `project.json → export`: `"animate_camera": bool` (default `false`) and
  `"camera_scale": number` (default `1`, range `0..100`, 3 decimals).
- `POST /api/projects/<id>/export` accepts both keys and validates them; the `GET`
  half returns them plus `"camera_available": bool` from the presence of
  `flow_camera.npz`, so the dialog can disable the row before the user clicks.
- Dialog row "Camera track" + "Camera movement scale", shown for `fbx`/`blend`,
  disabled with an explanation for `bvh` and when no track exists.
- Strings in `web/lang/*.js`: `dialog.export.camera`, `dialog.export.cameraScale`,
  `dialog.export.cameraNote`, `dialog.export.cameraUnavailable`.

### Checks

1. `check_fbx_camera_cpp.py` — build a take, export with the option off and on,
   then assert the off file has no `Camera` node and the on file's node count is
   one. Structural, no numpy needed.
2. `check_fbx_camera_blender.py` — the numeric gate: import the FBX in the shipped
   Blender, read `camera.matrix_world` per frame, convert back to OpenCV Y-up and
   compare against `flow_camera.npz` at `1e-4` relative error; assert the
   relationship holds with `place_at_origin` (offset applied) and `tpose` (frame
   −1 present, frame 0 unchanged). Blender is already a hard dependency of the
   bundle path, so this costs no new provisioning.
3. Extend `check_export_settings_cpp.py` for the two new fields' validation and
   round-trip, and for the stage key changing when they change.

### Risks

- **Roll convention.** A tracked VGGT camera has an arbitrary roll; a DCC that
  re-derives "up" on import will disagree. The check above measures the imported
  matrix, which is the only place this shows up. If Maya/Unreal disagree, the
  fallback is an option to zero the roll — do not guess it in the writer.
- **Scale.** VGGT translation is approximate display geometry; `camera_scale`
  exists because of that. Document it in the tooltip, as the bundle tool's comment
  already does.
- **Multi-take projects.** Only one camera track is exported per person today
  (the take the export ran on). Say so in the dialog note rather than silently
  picking one.

---

## B. Character assembly, fingers, presets, VRMA/GLB/NPZ

This is the largest piece and the one [blender-export.md](blender-export.md) item 6
explicitly deferred ("Missing, out of scope for now"). This plan lifts that scope
and splits it, so each milestone ships something usable.

**Status (2026-11-29): this section is the plan, and round 2 shipped it differently — read
[round2-flowhmr-retarget-face.md](round2-flowhmr-retarget-face.md) as the record.** Two places
below are superseded and would mislead a reader who took them at face value:

- **"What exists"** says user rigs, the mapping UI and presets are *none*. They exist now:
  `src/rig_map.{h,cpp}` (geometric slot inference), `tools/rig_infer.cpp`,
  `tools/rig_import_stage.cpp` with `rig_import.py` inside Blender, `tools/retarget_rig.cpp` (the
  character retarget), and the assembly panel with its HTTP surface (B2b in the round-2 document).
- **B.3's `retarget::fit` / `retarget::solve` / `retarget::unreachable` API was not built**, and
  neither was `src/rig.{h,cpp}`: the shipped design is per-bone rotation transfer with hinge
  solving inside `tools/retarget_rig.cpp`, keyed by the inferred slot map rather than by a
  generalised `Rig` type. The reasoning in B.3 is still worth reading — it is why the retarget
  applies a bone's rotation *delta* to the target's rest frame — but the signatures are not there
  to call.

### What exists

| Capability | State |
|---|---|
| Fixed 52-joint export rig fitted to any actor's proportions | `mixamo::skeleton`, `mixamo::target_rig`, `mixamo::source_rig` (`native_engine/src/mixamo.h`) |
| Retarget from source world rotations into that rig | `mixamo::from_source`, `mixamo::constrain_hinges` |
| BVH/FBX writing on that rig | `export_bvh.*`, `fbx_writer.*` |
| Skin weights and surface | `source_surface.*`, `smpl.*`; bound to the body rig in the bundle |
| Blender execution + bundle staging | `blender.cpp`, `blend_bundle.cpp`, `blend_export_scene.py` |
| User rigs, mapping UI, presets, VRMA, GLB, NPZ | **none** |

The Python reference has `mocap/retarget/` (Blender-based, Mixamo/VRM/PMX only,
22 body bones, and its own error text says manual mapping is unavailable). It is
a reference for *semantics* — offsets, stabilisation, foot calibration — not for
the UI or the mapping model.

The name rules in `rig_map.cpp` claim a chest / upper chest pair as Spine1 /
Spine2 (VRM humanoids: Spine → Chest → UpperChest) and a lone chest as Spine2.
Before 2026-12-25 both `chest` and `upperchest` matched the same slot, so a
VRoid rig mapped Spine1 and Spine2 to `J_Bip_C_Chest` and left
`J_Bip_C_UpperChest` unmapped (the chest was driven by the source's Spine2 and
the upper chest inherited it). The rules now give `upperchest` slot 9 and
`chest` slot 6 when an upper chest exists.

`retarget_rig`'s rest alignment (the constant rotation that makes a target's
rest bone direction match the source's before the source rotation is applied)
now skips the trunk — Spine, Spine1, Spine2 and Neck — as it already skipped
the multi-branch pelvis and chest. The source's rest spine directions are a
joint-layout curve (its Spine1→Spine2 leans 21° forward, Neck→Head 37°), not a
pose its own mesh carries; aligning a VRoid spine bone to it bent the chest
29° and the neck 31° forward at every frame (MMD neck 41°). The trunk now
takes the source's world rotations untouched (measured 0.00° offset per slot);
only the limbs, hands and fingers keep their rest alignment.

### B.1 Data model

Two files per character, one schema for presets. Both live in the character
library `<root>/characters/<char-id>/` — shared by every project since
2026-12-05 (a start-up migration adopts per-project copies); a project keeps
only its own take under `projects/<pid>/characters/<char-id>/`.

`<root>/characters/<char-id>/rig.json` — produced by import, never edited by
the UI:

```json
{
  "schema": "rgbmocap.rig/1",
  "source_file": "C:/rigs/mychar.fbx", "source_sha256": "...",
  "kind": "fbx|vrm|pmx", "units": "cm", "up": "y",
  "bones": [{"name": "Hips", "parent": -1, "t": [0,0,0], "q": [0,0,0,1],
             "length": 0.12, "flags": ["root"]}],
  "mesh": {"vertices": 51234, "indices": 98765, "uv": true,
           "materials": [{"name": "...", "textures": ["textures/body.png"]}]},
  "skins": {"joints": 187, "inverse_bind": "rig.bin#ibm"}
}
```

`rig.bin` carries the float buffers (vertices, indices are in `rig.json` if small
enough; inverse-bind, weights, bone rest matrices) so JSON stays readable.
Textures are copied or hard-linked under `textures/`, the way the bundle tool
copies `video.mp4`. Formats the browser and the GLB cannot read (a PMX's
`.tga`, an FBX's `.dds`) are re-encoded to `.png` through Blender at import,
and the recorded names follow the converted files — the records always name
something `textures/` actually holds.

`<root>/characters/<char-id>/map.json` — the assembly, edited by the UI:

```json
{
  "schema": "rgbmocap.rigmap/1",
  "rig": "<char-id>",
  "body":   {"Hips": "Hips", "Spine": "Spine", "Head": "Head", "...": "22 entries"},
  "fingers":{"LeftHandThumb1": "thumb_01_l", "...": "30 entries, may be null"},
  "root": "Hips",
  "ik": {"mode": "fk", "leftFoot": "足.L_IK", "leftToe": null,
         "rightFoot": "足.R_IK", "rightToe": null},
  "offsets": {"Head": [-20, 0, 0], "root": [0, 0.12, 0]},
  "reference": "t",
  "proportions": {"height": 1.72, "arm": 0.61, "leg": 0.84}
}
```

`offsets` are the reference's 校正值: per-bone XYZ degrees plus a root
translation in metres, applied after the retarget solve. `proportions` are
measured from the rig at import and used for limb-length matching.

Presets are the same document minus target-specific bone names, stored under
`<root>/presets/<name>.json` with a sibling `<name>.png` thumbnail; built-ins are
`pmx`, `vrm`, `mixamo`, `metahuman` and cannot be deleted, only reset. A custom
preset is matched to a new rig by bone-name and parent-relationship similarity,
then re-proportioned — the reference's behaviour, and the reason presets carry
proportions at all.

### B.2 Layering (who does what)

| Job | Runs in | Why |
|---|---|---|
| Parse FBX / VRM / PMX, bake armature transforms, emit `rig.json` + `rig.bin` + textures | Blender + `engine/rig_import.py` | Blender already ships for the bundle path and has the importers; three binary parsers in C++ is a large liability for no gain |
| Humanoid interpretation of a VRM (VRM 0.x `VRM.humanoid.humanBones` and VRM 1.0 `VRMC_vrm`) | C++ (JSON) or the import script | It is a JSON read; doing it in the script keeps one implementation |
| Mapping UI, presets, thumbnails | Browser (`web/*.js`, three.js) | Same UI stack as the viewer |
| Retarget solve, offsets, IK/FK, proportion fitting, export | C++ | Must work headless, in a stage, without Blender |
| Final bake into a user rig for FBX/VMD, and mesh/texture packaging | Blender + `engine/rig_export.py` | The rig evaluation and the FBX exporter already live there |

Two consequences worth stating up front: a **headless server without Blender can
retarget and export BVH/FBX on the fitted 52-joint rig but cannot import or bake
a user character** — the dialog must say so, the way it already disables the
Blender format; and `/api/health` gains `tools.blender` (exists) plus
`tools.rig_import` (the script's presence).

### B.3 Retarget generalisation (C++)

`mixamo::Rig` is a "52 joints, this hierarchy" type. Generalise rather than
special-case:

- New `native_engine/src/rig.{h,cpp}`: `Rig {names, parents, rest, ends, bind}`
  for N joints, with the vector/euler helpers lifted out of `mixamo` unchanged.
  `mixamo::Rig` becomes the built-in instance the default map produces.
- `retarget::fit(source_rest, rig, map, proportions) -> Fit` — per-chain scale
  (arm, leg, spine) from measured proportions, replacing the single `ratio`.
- `retarget::solve(fit, source_world, offsets, mode) -> Pose` — a generalisation
  of `mixamo::from_source` + `constrain_hinges`: body slots keep the current
  hinge logic, finger slots copy the source finger's world frame (the existing
  Mixamo finger path already does exactly this per finger), unmapped slots hold
  their rest local rotation, `offsets` are applied last, and `mode: ik` defers
  the legs to the target's IK controls at export.
- `retarget::unreachable(...)` returns residual reach errors instead of
  stretching — the current `constrain_hinges` already refuses to stretch; keep
  that contract and surface the residual as a warning line in the job log.

The 52-joint Mixamo path becomes the special case `map = builtin_mixamo`, so
`export_flow.cpp` keeps working while the general path is built, and
`check_fbx_export_cpp.py` stays a valid parity gate for it.

### B.4 Formats

| Format | Build | Notes |
|---|---|---|
| FBX on the user's rig | new `tools/rig_export` stage (Blender) or C++ node writer for a plain armature; prefer Blender, which already rebuilds the user's hierarchy | Optional skin (`mesh`), reference pose at frame −1, per-person placement preserved |
| VMD on a user PMX | existing Blender MMD path (`mocap/retarget/vmd_export.py` semantics), 30 fps, CP932 names | IK/FK switch per B2 |
| **VRMA** | `src/glb.{h,cpp}` + `src/vrma.{h,cpp}` | GLB with `VRMC_vrm_animation`: one node per VRM 1.0 humanoid bone (52 mapped from the take's 52 joints), a rotation channel per bone, translation from the hips, node offsets from the take's rest, specVersion 1.0. **Built 2026-12-02**: `tools/vrma_export.cpp`, gated by `check_vrma_cpp.py` — bone set (spelled per `io_scene_vrm`'s `HumanBoneName`), the VRM tree, unit quaternions equal to the prediction's own 6D rotations to 3e-8, hips equal to `trans`, and the rest offsets. `POST/GET /api/projects/<id>/vrma` reaches it with a receipt (`inputs.prediction`, stale on a re-decoded take), `motion.vrma` is served, and the dialog offers it as a format |
| **Skinned GLB** | `src/glb.{h,cpp}` + `tools/character_glb.cpp` from `rig.bin` | glTF 2.0 `skins` (joints, inverseBindMatrices), POSITION/TEXCOORD_0/JOINTS_0/WEIGHTS_0, four influences per vertex, indices as UNSIGNED_INT, one wrapper node carrying Z-up → Y-up. **Built 2026-12-02**: measured on the 杏山カズサ import — 187 bones, 39,144 vertices, 68,058 triangles into a 2.58 MB file; `check_character_glb_cpp.py` holds the wrapper, the rest translations, the inverse binds against the rest chain (1.6e-08) and the weights. Materials and textures are not embedded yet (the importer lists them; the files sit in `characters/<id>/textures`), and the mesh is the rest pose — no animation.. **Wired 2026-12-02**: `POST /api/characters/<name>/glb` writes `characters/<name>/character.glb` with a receipt (`inputs`: rig.json, rig.bin, the tool), `character.glb` is served from the character file list, and the assembly panel's button generates and downloads it; `check_vmd_character_cpp.py` exercises the route on a real PMX import (187 joints, 2.58 MB, served back).. **Materials 2026-12-02**: the importer now also records one material index per triangle (`mesh_<n>_materials`), so the export splits the mesh into one primitive per material, each with its own glTF material and base-colour texture; the images are embedded in the binary chunk (looked up in `characters/<id>/textures` first, then at the material's recorded source, and skipped when neither is readable). A rig imported before this change has no material index and comes out as one untextured primitive — re-import to get the split. Measured on the 杏山カズサ import: 13 materials, 4 embedded PNGs, 6.5 MB. |
| **NPZ** | `artifacts::save_npz` | `poses (T,52,3)` axis-angle, `trans (T,3)`, `betas (1,16)`, `mocap_framerate 30`, `fps`; root-space, no character offsets. **Built 2026-12-02**: `tools/npz_export.cpp` writes it from the prediction the take is decoded from, `POST /api/projects/<id>/npz` reaches it with a receipt (`inputs.prediction`, so a re-decoded take marks the file stale), and the dialog offers it as a format |

`glb_writer` is deliberately a *writer only* (JSON chunk + BIN chunk + accessor
plumbing, ~600 lines) with a reader added under `tools/` for the round-trip check
so the writer is never trusted untested.

Multi-person: FBX and VMD export one person per file (as today); VRMA and GLB
also export one person per file and the browser packs them into a ZIP, matching
the sibling product's behaviour (`-<person>.vrma` in one archive).

### B.5 Assembly UI

An overlay panel over the existing three.js viewer, draggable and resizable,
reusing `web/renderer.js`:

1. **Guided order** — spine → head → shoulders → arms → wrists → finger chains
   (left, then right) → legs → root, with a progress line ("12 / 22 body bones").
2. **Pick** — click a bone in the 3D view (raycast against bone segments, not
   meshes, so an occluded hand is still reachable) or type in the search box
   (target names, plus the Japanese/English aliases PMX rigs need).
3. **Auto-mirror** — on by default; confirming a left bone fills an empty,
   confidently-matching right bone, and never overwrites an existing or
   deliberately-cleared mapping.
4. **Inspect** — hold `R`/`G`/`S` and drag to temporarily rotate/translate/scale
   the picked bone, to see what it moves; release restores. Text inputs take the
   keys while focused.
5. **Correction values** — per-bone XYZ degrees and a root translation in metres,
   mirrored live on the opposite side while auto-mirror is on.
6. **Save and apply** — writes `map.json`, optionally saves it as a named preset
   (same name updates it, a new name forks it), then re-runs the preview
   retarget for that person without touching the reconstruction.
7. **Presets gallery** — built-in cards (PMX/VRM/Mixamo/MetaHuman) plus custom
   ones with thumbnails, a reset for built-ins and a delete for custom ones.

Assignment is per person: `project.json → chars: {"person_0000": "<char-id>"}`,
persisted so the next take reuses the same character, and multi-person projects
pick the person first.

Endpoints, as built (2026-12-05: the rig itself moved into a shared library, so its routes
are global): `GET/POST /api/characters` (a `preset` may replace the
`source` path), `GET /api/characters/<char-id>/skeleton`, `GET/POST
/api/characters/<char-id>/map`, `GET/POST /api/characters/<char-id>/glb` (and
`character.glb`), `DELETE /api/characters/<char-id>`; the take stays per project —
`GET/POST /api/projects/<id>/characters/<char-id>/take` (and `take.bvh`) —
and so do the MMD deliverable and the cards: `GET/POST /api/presets`,
`GET/DELETE /api/presets/<preset-id>`, `GET/POST /api/presets/<preset-id>/thumbnail` (and
`thumbnail.png`), and `GET/POST /api/projects/<id>/vmd`.

The thumbnail hangs on the *card* rather than on the character, which is the planning note this
paragraph used to disagree with: a picture belongs to the reusable thing — the card keeps its one
file, slot map and picture — so a character assembled by hand has no picture until it is saved as
a card. All sizes are bounded (rig JSON ≤ 8 MB, textures ≤ 64 MB total, a thumbnail ≤ 2 MB and a
PNG signature required) and all paths are resolved through `project::safe_child` or refused as a
single path component.

### B.6 Milestones

- **B1** — `rig_import.py`, `rig.json`/`rig.bin`, `map.json` schema, body-only
  mapping, assembly UI (items 1–6), built-in + custom presets, FBX on the user's
  rig, checks.
- **B2** — finger chains (30), IK/FK control bones, auto-mirror completeness,
  proportion matching, VMD on a user PMX.
- **B3** — `glb_writer`, VRMA, skinned GLB, NPZ, ZIP packing for multi-person.
- **B4** — PMX/VRM import paths and the addon decision below.

### B.7 Risks

- **FBX import fidelity.** Blender's FBX importer applies unit and axis
  conversion and may add/rename bones (`.L` suffixes, leaf bones). The import
  script must pin `global_scale`, `use_prepost_rot`, `ignore_leaf_bones` and
  record exactly what it did in `rig.json`, and the mapping UI must show the
  post-import names — never the file's original names.
- **Rigs whose proportions make a pose unreachable** (very short arms, missing
  fingers). Refuse to stretch, skip unmapped chains, and report per-chain
  residuals in the job log.
- **Blender-addon licensing and size** for PMX/MMD Tools and the VRM addon. If
  bundling is not acceptable, B4 degrades to "VRM via the glTF importer plus our
  own humanoid JSON read" and PMX is dropped — decide before starting B4.
- **Texture packaging** duplicates bytes per project. Hard-link where the
  filesystem allows and fall back to copy, the way `video.mp4` is handled.

---

## C. Motion quality: sole levelling and torso composite

Both are pure post-processing over arrays the pipeline already has. Neither
changes model precision, frame counts or resolution.

### C1. Sole levelling

**Reference:** the sibling product's `runtime_sole_alignment.py`, which operates
on exactly our inputs: rest joints, roots, per-frame quats, sole probes,
contact probabilities, the contact plan and fps. Our own reference tree does not
have it, so it is a port plus a vendored reference, not a parity port.

**Rule set** (from the reference; keep it, it is the whole value of the pass):

- Only two-point support counts: both patches of one foot at probability ≥ 0.65.
- Only moderate tilt is corrected; a large tilt is treated as an intentional
  pivot. One-sample transitions and fast rolls are left alone.
- Only inside a sustained stance span from the existing plan.
- Strength `0..1` interpolates between "no change" and "fully level"; `0`
  returns the input unchanged.

**Where it goes.** `correct::run` (`native_engine/src/correct.h` already carries
`quats`, `probes`, `probabilities`, the plan, `rest`, `roots`): compute levelled
ankle targets and their spans before the anatomical leg solve, then let the
existing solve consume them. Ankle **and** toe world rotations are otherwise
preserved; only the ankle target's roll is levelled. Never touch hand contacts.

**Options.** `sole_fit_strength` in `correction_settings` (`0..0.65..1`,
default `0.6`, `0` = off), surfaced in the correction panel next to the floor
height, included in the `correction` record so the stage key moves with it.
`api` and the dialog both expose it; the correction `GET` returns it.

**Checks.** `check_sole_level_cpp.py` against
`_legacy_python/reference_tools/sole_level.py` (a transcription with the upstream
header preserved): identical spans, applied mask, and ankle targets to `1e-6`;
plus a no-op assertion at strength 0 and an "intentional pivot untouched" case
built from a synthetic fast-roll probe.

**Not written, and not startable (2026-11-29): the reference module the gate names does not
exist.** `src/sole_geometry.cpp` shipped and is used by `source_animation.cpp`, but this gate was
never written, and the file it is specified against — `_legacy_python/reference_tools/sole_level.py`
— is absent: `reference_tools/` is not in the tree at all.

**What is gated instead (2026-11-30).** `check_sole_geometry_cpp.py` — the probe this levelling is
built on — used to print a skip and return 0 on every run: its reference comparison needs the ExMR
runtime (torch and smplx), which this machine does not have. Its invariant half runs now, wherever
the SMPL-X model is (this tree, or the reference tree beside it): four sole groups, finite numbers, a
root translation that carries the probes with it (measured 1.6e-08 m), and a neutral rest pose whose
four probes sit on the floor (spread 0.000 m). The values remain the absent reference module's
business. So this is a disclosed gap rather than a
to-do someone can pick up; it needs that transcription first. `third_party/` has FlowHMR,
KimodoMotionCorrection, OSNet and eigen, and no sole reference.

**Risk.** The thresholds are empirical. Ship them as constants in one header with
the reference's numbers, not scattered through the solve, so they can be tuned
without touching the pipeline.

### C2. Torso composite

**What it is.** The base checkpoint reproduces hip/shoulder swing better than the
standard one, but its leg locals cannot be copied: under a different pelvis
rotation the leg chain moves and the character floats. So: take the base result's
local rotations for pelvis, spine, neck and head (joints 0, 3, 6, 9, 12, 15),
keep the standard result's shape and root translation, and restore the standard
result's world-space ankles (position and foot orientation) with a two-bone leg
IK, plus a smoothed minimal pelvis drop when a target is unreachable.

**What it needs that we do not have.**

1. **A second converted checkpoint store.** `flow_dit_service` loads
   `graphs/flow/denoise_step.onnx` + `data/flow/decode_stats.npz`
   ([model-conversion.md](model-conversion.md)). The base checkpoint needs the
   same pair exported from the base weights — same exporter, different `--ckpt`,
   written to `graphs/flow_base/` and `data/flow_base/`. This runs on the Linux
   export host, not on Windows. Confirm before starting that the base checkpoint
   has the same architecture (the sibling product's benchmarks treat `base` and
   `latest` as interchangeable in step count, which is the evidence we have).
2. **Two generation passes.** The composite costs roughly one extra generation
   per take (SAM/camera are reused). On a 4-frame smoke clip that is seconds; on
   5,000 frames it is the dominant cost. Hence: **off by default**, opt-in per
   project, and the job log prints both pass times.

**Where it goes.** A new `tools/torso_fuse` executable (or a function inside
`flowhmr_project` once the shape settles) that takes the standard prediction, the
base prediction and writes the fused motion in place of the standard one, with a
receipt naming both inputs. `flowhmr_project` runs the base pass, then the fuse,
then continues to correction/export unchanged — correction must always see the
fused motion, never the standard one plus a flag.

**Options.** `flow_options.torso = "off" | "composite"` (default `off`),
`flow_options.torso_fallback = "standard" | "fail"` for the unreachable-ankle
case, in the `flow_options` record so the stage key moves. `/api/health` reports
`models.flow_base = {ready: bool}`; the dialog disables the option with an
explanation when the base graphs are missing.

**Checks.** `check_torso_fuse_cpp.py` against
`_legacy_python/reference_tools/torso_fuse.py` (transcription of the reference
module): fused locals, ankle positions to `2e-3 m`, no bone-length change, and
identity when the two inputs are the same array. Plus an end-to-end run on the
recorded project comparing frame counts and exportability.

**Not written, and not startable (2026-11-29): the reference module the gate names does not
exist.** `src/surface_roll.cpp` shipped and is used by `source_animation.cpp`, but this gate was
never written, and the file it is specified against — `_legacy_python/reference_tools/torso_fuse.py`
— is absent: `reference_tools/` is not in the tree at all. So this is a disclosed gap rather than a
to-do someone can pick up; it needs that transcription first. `third_party/` has FlowHMR,
KimodoMotionCorrection, OSNet and eigen, and no sole reference.

**Risks.** The quality claim is subjective — do not put "better" in the UI, put
"composed from the base checkpoint" and let the user compare. Doubling generation
time on a long clip will surprise people if the option is anywhere near the
default, so it is not.

---

## D. Face: parameter layer, expression bones, driver points

### What exists

| Piece | Upstream (Python) | This tree |
|---|---|---|
| Face capture | `mocap/face_{capture,data,tracks,runtime,neutral,surface,overlay,playback,smoothing}.py`, `face_worker_boot.py`, `installer/face-windows.lock` | **nothing** |
| Model | MediaPipe 0.10.32 CPU overlay in the ExMR interpreter: `face_landmarker.task` (float16 v1, SHA-256 `64184e22…`) + `canonical_face_model.obj` (v0.10.32) | **nothing** |
| Output | per person `face_capture.npz` v2: 478 landmarks (incl. iris), 52 ARKit channels, valid mask, source frames; `face_neutral.json` | **nothing** |
| Delivery | `.txt` sidecar, Unreal Live Link Face `.csv`, `<subject>_Face` Live Link subject → UE plugin | **nothing** |
| Blender | **none** — the bone-stream add-on is body bones only; the bundle carries no shape keys | **nothing** |

The capture itself is offline: it runs on the prepared clip after body
reconstruction, locates each face from the person's body box (a 0.44–0.9 ×
height square, resized to 384) or from the saved actor motion in MAMMA and
PromptHMR, and never runs during playback.

### Why not ARKit-first

The 52 channels are *free on the capture side* — the MediaPipe task emits them
alongside the landmarks, so avoiding them is not the saving. The cost is on the
**target** side: 52 shape keys per character, a per-rig mapping table, and
channel semantics that most riggers get wrong (`mouthShrugUpper`,
`cheekSquintLeft`). Meanwhile we already have 478 three-dimensional landmarks,
which is strictly more information than 52 weights.

So: the capture stage emits **both** (parameters for our sinks, the 52 channels
kept in the same archive for a future ARKit sink), and the **default sinks are a
semantic parameter layer**, not blendshape names. The ARKit paths — CSV export,
Unreal `_Face` subject — stay out of scope until someone asks for Unreal.

### D.0 The parameter layer (`face_track`)

One new stage tool, `tools/face_track`, CPU, ONNX Runtime, no new runtime
overlay. Inputs: the prepared clip, the person's tracking boxes, the registered
body surface (for the head-local frame), settings. Output per person:

```
<person>/face_params.npz
  version, fps, frames
  values   (frames, P)  f32   P = parameter count
  valid    (frames,)    u8    0 = missing, 1 = tracked, 2 = held, 3 = reference
  head     (frames, 4, 4) f32  head-to-head-local (SVD fit, same as face_surface)
  source_frames (frames,) i32  source clip frame per output frame
  arkit    (frames, 52) f32   optional, from the blendshape head, unused by default
```

**Head-local frame.** The reference binds landmarks to the body surface with an
SVD similarity fit (`mocap/face_surface.py`) over the stable landmark set
(`face_data.py: STABLE` = 33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 2). Reuse
that idea: fit the canonical face model to the detected landmarks once per
frame, then compute every parameter in that frame. This is what makes the values
independent of body motion, camera roll and head drift.

**Parameters (~28).** Every one is a ratio, an angle or an inter-landmark
distance normalised by a stable face measurement — never an absolute coordinate,
because MediaPipe's z is too noisy to differentiate.

| Parameter | From | Formula |
|---|---|---|
| `jawOpen` | 14, 13, 10, 152 | inner-lip gap / face height |
| `jawSide`, `jawForward` | 152 vs 1 | horizontal / depth offset of chin from nose tip, normalised |
| `blinkL`, `blinkR` | 159/145, 386/374 plus eye corners | lid gap / eye width, clamped 0–1 |
| `squintL`, `squintR` | lid landmarks vs eye centre | derived from the same eye set; no extra bone |
| `browUpL/R`, `browInnerL/R` | 105/334 peak vs eye centre, 107/336 inner | vertical and horizontal displacement / interocular distance |
| `mouthCornerUpL/R`, `mouthWide` | 61, 291 vs mid-lip | corner vector / mouth width |
| `lipPucker`, `lipRollUpper`, `lipRollLower` | 13/14 vs 0/17 | inner-vs-outer lip gap ratios |
| `cheekUpL/R` | cheek points tracking the corner | vertical displacement / mouth width |
| `gazeX`, `gazeY` | iris centres 468, 473 | iris position ratio between corners → angle |
| `headYaw`, `headPitch`, `headRoll` | SVD fit of the whole set | Euler of the fitted rigid rotation |

Left/right is the *subject's*, resolved once and frozen by a check: the
project's own eye contours start at 33 and 263 (`face_data.py: CONTOURS`), and
the iris centres are 468 (one eye) and 473 (the other). Do not guess in code —
make the check assert the sign, then never revisit it.

**Gaps and calibration.** Three states, no interpolation across them:
`tracked` keeps the value, `held` repeats the last `tracked` sample (this is what
prevents a ghost expression across an occlusion), `missing` before the first
detection emits nothing and the sinks fall back to neutral. Neutral calibration
is per person and per capture: a chosen frame becomes zero for preview and every
sink, stored beside the project the way upstream stores `face_neutral.json`.
Smoothing reuses the One Euro profiles upstream settled on — blink and gaze
(9, 3.2, 32), jaw and mouth (4.5, 1.8, 24), everything else (2.4, 0.9, 16) — and
is computed once in capture order so seeking and looping never change a frame.
`tongueOut` is not derivable and is not a parameter.

### D.1 Expression bones (default sink)

20 bones appended **after** the 52 body/finger joints, all parented to `Head`,
so they inherit head rotation and body placement for free:

| Bone | Parent | Drive | Parameter | Range |
|---|---|---|---|---|
| `jaw` | Head | rotate X | `jawOpen` | 0–22° |
| `jawSlide` | Head | translate X/Y | `jawSide`, `jawForward` | ±1.5 cm |
| `eye.L`, `eye.R` | Head | rotate X/Y | `gazeX`, `gazeY` | ±25° |
| `lidUpper.L/R` | Head | translate ±Y | `blinkL/R` (+`squintL/R`) | 0–1.6 cm |
| `lidLower.L/R` | Head | translate ±Y | `blinkL/R` (shared) | 0–0.6 cm |
| `browInner.L/R` | Head | translate X/Y | `browInnerL/R`, `browUpL/R` | ±1.2 cm |
| `browOuter.L/R` | Head | translate Y | `browUpL/R` | ±1.2 cm |
| `mouthCorner.L/R` | Head | translate X/Y | `mouthCornerUpL/R`, `mouthWide` | ±1.5 cm |
| `lipUpperMid` | Head | translate Y | `lipPucker`, `lipRollUpper` | ±1.0 cm |
| `lipLowerMid` | Head | translate Y | `lipPucker`, `lipRollLower` | ±1.0 cm |
| `cheek.L/R` | Head | translate Y | `cheekUpL/R` | 0–1.5 cm |
| `nose` | Head | rotate X | `cheekUpL/R`, `squintL/R` derived | ±4° |
| `tongue` | Head | reserved, unkeyed | — | — |

Rotation for jaw and eyes (there is a pivot), translation for everything else,
because a translation point binds cheaply in any rig — Copy Location, a distance
driver, or a shape-key driver curve — and needs no pivot convention agreement.

Implementation notes:

- **Rest pivots** come from the same head-local landmark frame: jaw pivot at the
  jaw joint (between 152 and 234/454), eye pivots at the eyeball centres, lid and
  brow points at their own landmarks, root offsets scaled by face height so the
  values are anthropometric rather than absolute.
- **Export** reuses the existing writers: `expected_bones` becomes 72 for a face
  take (the generalisation already exists upstream in `fbx_writer.py` and is
  listed in the Part B work). The `tpose`/`rest_pose` frame at −1 keys every
  expression bone at neutral. BVH also carries them — names contain dots, which
  Blender and Maya accept; the check asserts the round-trip.
- **A body-only variant stays available.** Some pipelines reject extra joints, so
  the face bones are a separate export flag, not a change to the default 52-bone
  file. Correction, placement and the camera never see them.
- **No per-character rig work.** The 20 bones are a fixed, documented contract; a
  character author binds them once and reuses the binding for every clip.

### D.2 Driver points (flexible sink)

When the target rig already has its own facial controls (AdvancedSkeleton,
Faceit, a custom controller rig), bones are in the way. Emit points instead:

```json
{
  "schema": "rgbmocap.facepoints/1",
  "fps": 30, "space": "head_local",
  "points": [{"name": "mouthCorner.L", "rest": [0.031, -0.012, 0.061],
              "kind": "translate", "parent": "Head"}],
  "frames": [{"frame": 0, "t": [[0.031, -0.012, 0.061]], "q": [[0,0,0,1]]}],
  "state": ["tracked"]
}
```

Same 22 named points (plus the three head-rotation channels), same neutral and
held semantics as the bones, so a project can switch sinks without recapturing.
A Blender script shipped as data (`native_engine/tools/face_points_import.py`,
the same pattern as `blend_export_scene.py`) creates one Empty per point, keys
translation with `LINEAR` interpolation, and offsets them by the reference pose
frame when one was exported. An FBX-Null variant of the same data is written on
request, which Maya, Blender and Unreal all accept.

### D.2b Control points driving bones (the rig form, 2026-12-02)

A third sink sits between the two: the same twenty drives, exported as a rig where **a
control point drives a bone**. `face_rig_export` writes the binding (`rgbmocap.facerig/1`):
one bone per drive, its rest in interocular distances, and whether its point *translates* it
(lids, brows, mouth, cheeks — 16 bones) or *aims* it (jaw, eyes, nose, tongue — 4, aimed with
Damped Track at a target). `face_rig_import.py` builds them in Blender over the empties
`face_points_import.py` keys, one constraint per bone, all of it hanging under the head joint.

For a joint to be driven by a point at all, its point has to move: `face_points` now reports a
rotating bone's point as the **displacement of the rotated forward axis** (`0.2` interocular
distances times `R·forward − forward`), so a neutral frame still sits exactly on every rest
point — which the old point sink required — and opening the jaw moves its target instead of
leaving it parked on the pivot.

Measured through `check_face_rig_cpp.py` (Blender, synthetic take where the jaw opens and the
left lid closes): **16 translated bones land on their points to 0.0 m, and the 4 aimed bones
point at theirs to 0.00°**. `check_face_points_cpp.py` still holds the neutral-on-rest and
one-point-per-drive properties.

Both face deliverables are reachable from the application (2026-12-02): `POST
/api/projects/<id>/face/arkit` writes `face_arkit.json` (the whole ARKit 52-name vocabulary x
frames — 28 of them driven, the rest zero, and narrowed to the names the remembered head actually
has — with the head pose beside them), `POST .../face/rig` writes `face_rig.json` and the
`face_points.json` a rig binds, and all three files are served from the project.
`check_face_export_route_cpp.py` drives them over HTTP: no face parameters is a 400, the ARKit
document parses as 52 x frames, the rig carries 20 bones and both point kinds, and a GET is
refused.

A rig whose weight list is not ARKit's names is not a special case: `face_arkit_export --names
<list.json|list.txt>` writes exactly that list (the project remembers it as `export.face_names`),
and sides are matched under `face_arkit::key`, so `eyeBlinkLeft` and `eyeBlink_L` are one weight.
`check_face_arkit_cpp.py` runs both: a rig's own longer list (57 names in the check) comes out with
28 driven and the rest at zero, and the licensed VRoid/PerfectSync head — which spells 36 of the 52
differently — still meets all of them.

### D.3 MMD morph (optional sink)

Map 8–12 coarse parameters onto PMX expression names (`まばたき`, `あ`, `笑い`,
`怒り`, `II`/`ω`) and write a VMD **morph track** — the format already has one,
and `mocap/retarget/vmd_export.py` writes the file today, so this is a small
addition: morph name table, weight clamping, the same 30 fps sampling as the
bone track. No new format, no new rig work beyond the PMX's existing
expressions.

### D.4 Deliberately out of scope

- **ARKit CSV and the Unreal `_Face` Live Link subject.** The 52 channels are
  captured and stored, so adopting them later is a sink, not a re-capture — but
  only when Unreal delivery is actually wanted.
- **glTF morph targets.** Would serve Blender, Unity, Godot and the web at once
  with one file; it belongs with the Part B3 `glb_writer`, not here.
- **Blender shape keys.** Requires either a 52-target dummy head or per-rig shape
  keys; the two sinks above cover the same rigs without that preparation.
- **Live webcam capture.** Everything above is saved-clip playback, matching
  upstream. A live path would need its own synchronization and gap policy.
- **Landmark overlay in the browser.** Useful for diagnosis, not required for any
  sink; decide after D1 ships.

### D.5 Where it runs

`tools/face_track` is its own stage, like `hand_refine`: inputs are the clip
receipt, the tracking boxes and (optionally) the surface, so re-running face
tracking never invalidates the flow, SAM or correction stages, and a failed face
pass never blocks a body export. Model conversion is one new group in
`docs/model-conversion.md`: the three graphs from `face_landmarker.task`
(detector, 478-point landmarker, blendshape head), float32 or fp16, plus
`canonical_face_model.obj` — no CUDA requirement, the whole stage is CPU.

Because the reference crops a square from the *body* box and lets MediaPipe do
its own detection, the detector graph may be skippable on most frames (box
staleness is the risk, not correctness). Decide by measurement in D0; the stage
contract does not depend on the answer.

### D.6 Checks

1. `check_face_params_cpp.py` — parameter layer against a vendored reference
   transcription over a recorded `face_capture.npz`: every parameter to 1e-5,
   the three-state mask exactly, and `held` values bit-identical to the last
   tracked sample.
2. `check_face_bones_cpp.py` — 74-bone hierarchy, neutral rest, and the exported
   FBX/BVH forward-kinematics reproducing the computed pivots to 1e-4 m; the
   body-only variant still produces the byte-identical 52-bone file.
3. `check_face_points_cpp.py` — schema, frame alignment with the motion export
   (reference pose at −1, combined-scene offsets), `LINEAR` keys, monotone
   clamping.
4. Property checks inside the three: blink is monotonically increasing as the lid
   gap closes, yaw sign follows the head turn, a synthetic occlusion yields
   `held` then neutral at the start of the clip, and strength/neutral 0 returns
   the rest values.
5. `check_face_c1c_cpp.py` — C1c, below: the parameter *values* on a real frontal
   close-up, not just the artifact contract. **Green since the 2026-11-29 repair** (five defects in `face_track`; see D.6).

### C1c: the value gate, measured (2026-11-29)

Until now the face stage was gated on contract, never on values, because the
tree's only face clip was a screen recording of the application's own window
(MediaPipe finds no face in it). A half-body close-up was supplied on 2026-11-29
(`U:\toyxyz_RGBMocap\example_data\halfbody\video.mp4`: 2048×1080, 203 frames at
30 fps, a frontal face 355 px wide, measured with OpenCV's Haar detector over
five sampled frames). `check_face_c1c_cpp.py` builds the minimal project
`face_track` reads — `project.json` with only `frames`, `fps` and a
`person_frames` take window, the clip as `input.mp4`, and
`people/person_0001/tracking.npz` boxes; no `project.json` width/height and no
`K` are needed — runs the stage, prints one row per frame of the gated channels,
and gates the numbers.

**Measured 2026-11-29 — the first run was red on every value gate, and the numbers were the
evidence.** Before the repair (kept, because it is what directed it):

| Gate | Measured (before) | Limit | Result |
|---|---|---|---|
| fixture is a close-up | frontal face 355 px wide | >= 200 px | OK |
| detector finds the face | 203/203 frames, best confidence 0.97 | >= 95% | OK |
| landmarker returns a sample | 198/203 tracked, 5 held | >= 90% | OK |
| parameters finite and in range | all 24 finite, ratios -1..1.5, angles <= 180 | - | OK |
| gated channels vary | none constant | - | OK |
| jaw responds | `jaw_open` spans 1.02 | >= 0.15 | OK |
| blink is brief | closed (> 0.7) on 89% of frames, longest run 65 | <= 25%, run <= 20 | **FAIL** |
| head pose stays frontal | 6% of frames within 60 deg, yaw -101..155, pitch -76..13, roll -157..3 | 95% within 60 deg | **FAIL** |

Five defects came out of following those two failures into `face_track`, each fixed and
commented where it lives:

1. **Output selection was dead code.** Both graphs declare dynamic dimensions (`-1,1,1,1434`,
   `-1,1,1,1`, `-1,1`, and the detector's `-1,896,16`), so an element count read from
   `GetOutputTypeInfo` is *negative* and every "find the output by element count" test fell
   through to its default. Presence was therefore read from whichever output sat at the
   default index — on this clip a value near 114, against a logit that lives near 0 and sits
   at -24 on a background crop. Counts are now taken from the tensors a run returns. This is
   also why the detector never produced a box on any clip.
2. **The landmarker's input range.** Fed raw 0..255, 22% of the returned landmarks fall inside
   the crop the model was shown; fed `(x - 127.5)/127.5` — the range it was trained on — 89%
   do. The stage shipped 0..255 because that is what the face-less mannequin clip preferred.
3. **The landmark axis order.** Read as `(x, depth, y-up)` the eyes come out level with the
   mouth; read as MediaPipe's `(x, y, z)` they sit 120 px above it on a 350 px face.
4. **The head basis was mirrored.** `head_frame` built "right" from whichever eye group the
   index list happened to start with, so a frontal face read as turned 180 degrees with its
   roll flipped. It is now resolved by image x, as `compute` already did.
5. **The detector's anchors.** MediaPipe's face detector sets `fixed_anchor_size` (every anchor
   is the whole 128 px input); the stage used the SSD-style per-layer size, leaving the box
   ~20% small.

After the repair the same check reports, on the same clip:

| Gate | Measured (after) | Limit |
|---|---|---|
| detector finds the face | 203/203 frames, best confidence 0.97 | >= 95% |
| landmarker returns a sample | 203/203 tracked, 0 held | >= 90% |
| blink is brief | closed on 15% of frames, longest run 6 | <= 25%, run <= 20 |
| head pose stays frontal | 100% within 60 deg (yaw -12..7, pitch -21..4, roll -8..2) | 95% within 60 deg |
| jaw responds | `jaw_open` spans 0.86 | >= 0.15 |
| squint | varies on both eyes | non-constant |
| deterministic | byte-identical on a re-run | - |

Two things the repair deliberately did not settle, recorded rather than papered over:

- **The detector's box disagrees with a Haar proxy by ~40 px, and the proxy turned out to be the
  weaker witness.** A first measurement read that as "the decode is a cell off": the anchor whose
  box explains the Haar face was 114-146 while the score's argmax picks 724, and no permutation
  of the anchor grid tried here explained the gap. A second measurement weakens the claim: the
  disagreement is **42 px whatever the crop is** (0.20, 0.44 and 0.80 crop shares; 501 and 680 px
  squares), and a bias in the *anchor decode* would scale with the crop instead. A constant
  image-space offset is what a Haar box whose centre sits off the face produces, so the detector is
  not proven wrong — the claim is withdrawn rather than reversed, because neither side has a better
  witness on this clip. What is measured and does not depend on it: with the crop chosen by
  presence, the landmarker tracks 203/203 frames and its channels respond correctly, and the stage
  deliberately does not *depend* on the box — both crops are offered and the presence logit
  decides, which is the one judge measured to be right on a face (93) and on background (-24).
- **Squint and blink are the same measurement from 478 landmarks.** `squint` is now the
  narrowing that is *not* a blink — narrowing times `(1 - blink)`, peaking at a half-shut eye.
  That is a convention, not a trained distinction; the blendshape head (`face_blendshapes.onnx`)
  is still not run.

**Still unverifiable here.** Iris/gaze (landmarks 468/473) and the blendshape head remain
unverified on a real face, and the blink channel is gated on being *brief* rather than on
correlating with an independent eye measurement (r = +0.08 before the repair, not re-measured
since — that assertion is the next one worth adding). A profile view still yields garbage
landmarks, so a fit residual threshold should decide `missing` rather than data.

### D.7 Risks

- **Left/right and iris indices.** A wrong side produces a subtly mirrored face
  that survives review. Fix the convention in one check and never re-derive it.
- **Border and profile views.** Clamping the crop and holding through misses is
  required; a profile face yields garbage landmarks, so treat a fit residual
  above a threshold as `missing`, not as data.
- **Extra joints in DCCs.** Auto-rig and engine importers sometimes assume a
  humanoid-only skeleton; that is why the body-only variant exists and why face
  export is opt-in.
- **Neutral drift between takes.** Calibration is per capture; a project with two
  clips of the same person can disagree. Record the capture identity with the
  calibration and invalidate on re-capture, as upstream does.

---

## Verification gates

| Gate | Kind | State in this tree |
|---|---|---|
| `check_fbx_camera_cpp.py` | numeric: reads the written FBX back — camera Model/NodeAttribute, focal from `K`, key grid, the tracked travel `C_f − C_0`, the view direction vs `flow_camera.npz`, `--camera-move 0` still, and a track shorter than the take | **written 2026-12-02**; the camera node, 27.02 mm lens from fx 1441.1 over 1920, travel to 2e-11 m and view to 0.013° all read back |
| `check_fbx_camera_blender.py` | numeric: imported camera vs `flow_camera.npz`, `place_at_origin`, `tpose` | **not written**: the FBX reader above does the numeric comparison, so Blender would only re-assert the importer; the `tpose` key offset (the camera is keyed on the body's grid, not the prepended T-pose's) is the case it would add |
| `check_export_settings_cpp.py` | option validation + stage key | present |
| `check_rig_import.py` | `rig.json` schema, hierarchy integrity, names as imported | **only the C++ half exists here** (`check_rig_import_cpp.py`); the Python one belongs to the reference tree |
| `check_retarget_generic_cpp.py` | user-rig solve vs the 52-joint special case on the same input | **not written and nothing is missing**: the source side is always the 52-joint take and `check_retarget_rig_cpp.py` already retargets onto a 149-bone character |
| `check_rigmap_roundtrip.py` | `map.json` + presets: save/load, mirror, reset, proportion refit | **not under that name**: the map is gated by `check_character_api_cpp.py` and `check_character_presets_cpp.py`, and the L/R flip by the assembly selftest (`flip=true`) |
| `check_glb_cpp.py` | GLB header/chunk layout, accessor bounds, reader round-trip | **not written; this port has no GLB writer** |
| `check_vrma_cpp.py` | humanoid bone set, channel count, frame rate, root translation | **not written; the port exports VMD, BVH and FBX, not VRMA** |
| `check_npz_export_cpp.py` | key set, shapes, dtype, fps, and every axis-angle pose rebuilding the prediction's 6D matrix | **written 2026-12-02**; worst element 1.0e-07, with `check_npz_route_cpp.py` holding the route (404/400, shapes, receipt, stale, serving) |
| `check_sole_level_cpp.py` | vs vendored reference, no-op at 0, pivot untouched | **not written; the reference module never existed** — see C1, which also says what is gated instead |
| `check_torso_fuse_cpp.py` | vs vendored reference, bone lengths, identity case | **not written; the reference module never existed** — see C2 |
| `check_face_params_cpp.py` | vs vendored reference over a recorded capture; three states; held is bit-identical | present |
| `check_face_bones_cpp.py` | 74-bone hierarchy, neutral rest, FK round-trip, body-only file unchanged | present |
| `check_face_points_cpp.py` | schema, frame alignment, LINEAR keys, clamping | present |
| `check_face_c1c_cpp.py` | C1c values on a real close-up: detector/landmarker coverage, finite/in-range/varying, blink brevity, frontal head pose, jaw span. **Green since 2026-11-29** — five defects in the stage were found and fixed by it; see D.6 | present |
| `check.cmd` | everything above runs with the rest | present — 110 checks |

Existing gates that must stay green throughout: `check_fbx_cpp.py`,
`check_fbx_export_cpp.py`, `check_bvh_cpp.py`, `check_export_flow_cpp.py`,
`check_full_chain_cpp.py`, `check_cameras_cpp.py`, `check_correction_cpp.py`.

---

## Open decisions

1. **Camera option default.** Proposed `false`, remembered per project. The
   sibling product exports it only inside the `.blend`.
2. **Standalone camera file.** Should the FBX camera also be written as a sidecar
   (`motion_camera.json`, world-to-camera per frame, documented convention) so a
   DCC without FBX camera support still gets the track? Proposed: yes, only when
   the option is on, zero extra cost.
3. **PMX/VRM import source.** Bundle MMD Tools and the VRM addon (size,
   licensing), or restrict B4 to VRM via the glTF importer and drop PMX?
4. **Base checkpoint.** Is shipping a second converted checkpoint acceptable in
   the model store (licensing and size both), or should C2 be gated behind a
   user-provided conversion with a documented recipe only?
5. **Sole strength default.** `0.6` (the sibling product's) or `0` (off until the
   user opts in)? Proposed `0.6`, because it is a small, reversible pose change
   and users notice floating feet far more than a levelled one.
6. **Preset sharing.** Are custom presets project-local (`<project>/presets/`) or
   installation-global (`<root>/presets/`, proposed, matching how the sibling
   product carries them across jobs)?
7. **ARKit channels.** Keep the 52 channels in `face_params.npz` from day one
   (proposed: yes, they cost nothing and make a future CSV/Unreal sink a
   formatter), or drop them until needed?
8. **Blender delivery for D2.** Ship a plain script under `native_engine/tools/`
   (proposed, consistent with `blend_export_scene.py`) or an installable add-on
   ZIP like upstream's bone stream? A ZIP is the answer once a second face script
   exists or the panel needs UI.
9. **Face detector graph.** Skip it and trust the body-box crop, run it every N
   frames, or every frame? Decide by measurement in D0; the stage contract is the
   same either way.
10. **Expression-bone contract.** Publish the 22 names, pivots and ranges as
    user-facing documentation (proposed), so third-party rigs can bind to them
    before the first export exists?
11. **MMD morph set.** Which 8–12 parameters, and are the PMX expression names a
    fixed table or editable per character?
