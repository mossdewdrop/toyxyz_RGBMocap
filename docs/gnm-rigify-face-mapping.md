# GNM expressions → Blender Rigify Human face controls (generated rig)

Research note: how the GNM face track (`face_arkit.json` / `face_gnm.npz`) can drive the
face of a character built on Blender's bundled Rigify **Human** metarig, **after Rigify
has generated the rig** — i.e. the control set an animator actually moves, not the bare
metarig bones. Everything below was read from and verified in the Blender 5.3 install on
the server (`…/blender-5.3.0-linux-x64/5.3/scripts/addons_core/rigify/`) by generating
the Human rig headless (`rigify.generate.generate_rig`).

## 1. What the generated rig gives you

`metarigs/human.py` assigns `faces.super_face` to the `face` bone (line 1498) and the
body rigs to the rest. Generating it produces a rig of **706 bones**: `ORG-*`,
`DEF-*`, `MCH-*`, `VIS-*` helpers plus **88 face controls** in three bone collections.

| collection | count | controls |
|---|---|---|
| `Face` (special) | 12 | `eyes`, `eye.L`, `eye.R`, `master_eye.L`, `master_eye.R`, `ear.L`, `ear.R`, `jaw_master`, `teeth.T`, `teeth.B`, `tongue_master`, `nose_master` |
| `Face (Primary)` | 24 | `brow.T.L.001–.003`, `brow.T.R.001–.003`, `cheek.B.L.001`, `cheek.B.R.001`, `chin`, `lid.B.L.002`, `lid.B.R.002`, `lid.T.L.002`, `lid.T.R.002`, `lip.B`, `lip.B.L.001`, `lip.B.R.001`, `lip.T`, `lip.T.L.001`, `lip.T.R.001`, `lips.L`, `lips.R`, `nose.002`, `nose.L.001`, `nose.R.001` |
| `Face (Secondary)` | 52 | `brow.B.L/R(.001–.004)`, `brow.T.L/R`, `cheek.T.L/R.001`, `chin.001`, `chin.002`, `chin.L/R`, `ear.L/R(.002–.004)`, `jaw`, `jaw.L/R`, `jaw.L/R.001`, `lid.B.L/R(.001, .003)`, `lid.T.L/R(.001, .003)`, `nose`, `nose.001/.003/.004/.005`, `nose.L/R`, `tongue`, `tongue.001–.003` |

Rest layout is the metarig's: character faces **−Y**, up **+Z**, character's left
**+X** (`brow.T.L.002` at x=+0.059, `eye.L` at +0.052). Every control is an unconnected
widget bone (custom shape `WGT-RIG-m_<name>`), so it can be **moved** as well as rotated.

**How the controls drive the mesh.** The 83 face `DEF-*` deform bones are each a
`STRETCH_TO` constraint aimed at the *next* tweak control:
`DEF-lid.T.L.002 → MCH-lid.T.L.003`, `DEF-brow.T.L.002 → brow.T.L.003`,
`DEF-lip.T.L.001 → lips.L`, `DEF-chin → chin.001`, `DEF-cheek.B.L.001 → brow.T.L`,
`DEF-nose.002 → nose.003`, `DEF-jaw → chin`. The face is a **control cage**: you move the
tweak controls in 3-D and the DEF bones stretch between them, dragging the skinned
surface. So the natural drive is **translation** of the tweak controls, not rotation.

**Special controls**

- `jaw_master` (head at the jaw hinge, 0,−0.063,1.874): **rotate about world +X** to open
  the jaw. Its children (`chin`, `chin.L/R`, `lip.B`, `lip.B.L/R.001`, `cheek.B.*.001`,
  `lips.L/R`, `teeth.B`, `tongue_master`, `jaw.*` tweaks) ride along. Verified: +X 20°
  moves `chin` from (0,−0.152,1.739) to (0,−0.100,1.717) — down and back.
- `eyes` (placed in front of the face at y≈−0.43) and `eye.L`/`eye.R` (children of
  `eyes`): the eye aim targets. `MCH-eye.L` `DAMPED_TRACK`s `eye.L` → the eye deform
  bone `ORG-eye.L` follows. Move the control (or `eyes` for both) to look around:
  the control sits ≈0.31 m in front of the eyeball, so a displacement `d` turns the eye
  by `atan(d / 0.31)` — 60 mm ≈ 11°, 0.11 m ≈ 20°. Verified: `eyes` +Z 60 mm moves the
  `ORG-eye.L` tail up (1.894 → 1.899), `eyes` +X 60 mm moves it toward +X.
- `master_eye.L/R` (parent of the lid and lower-brow tweaks): move the whole eye region.
- `teeth.T`, `teeth.B`, `tongue_master`, `nose_master`, `ear.L/R`: tweak controls;
  `teeth.B` and `tongue_master` are children of `jaw_master`.

(The metarig's own face bones are the same names, 92 bones under `face`/`spine.006`,
64 connected → rotation only. They are the `ORG-` bones after generation. The bare
metarig is only a fallback for a character that was never rigified; the generated rig
is the target.)

## 2. GNM vocabulary

GNM gives `face_gnm.npz` (`expression (T,383)` PCA, `openxr (T,68)`, `arkit (T,52)`)
and the project's `face_arkit.json` (the 52 ARKit weights per frame). **Use ARKit-52 as
the bridge**: it is already auto-exported after a GNM face stage, it is the vocabulary
the character shape keys use, and it maps one-to-one onto the Rigify face control groups
(brows, lids, gaze, jaw, lips, cheeks, nose, tongue). The GNM→ARKit table is
`gnm_openxr::arkit_table()` (68 OpenXR → 52; `eyeBlink` is the remapped
`clamp((raw eyes_closed − 0.2)/0.3)`).

## 3. Mapping ARKit-52 → generated face controls

All motions are **world/armature space** (left +X, up +Z, forward −Y) and per weight
1.0; `L` entries mirror to `R` by flipping X. Magnitudes are starting values tuned to
the GNM head's size (head ≈ 0.23 m, mouth ≈ 0.09 m) and the Rigify control rest layout.

| ARKit | control(s) | motion |
|---|---|---|
| `jawOpen` | `jaw_master` | rotate +X 22° (children follow) |
| `jawLeft` / `jawRight` | `jaw_master` | rotate ±Z 10° (whole jaw sideways) |
| `jawForward` | `jaw_master` | translate (0, −0.004, 0) |
| `mouthClose` | `lip.T`, `lip.B` | translate `lip.T` −Z 3 mm, `lip.B` +Z 3 mm |
| `mouthSmile_L/R` | `lip.T.L/R.001`, `lip.B.L/R.001`, `lips.L/R` | translate (±0.005, 0, +0.008) |
| `mouthFrown_L/R` | same | translate (0, 0, −0.006) |
| `mouthStretch_L/R` | `lip.T.L/R.001`, `lip.B.L/R.001` | translate (±0.007, 0, 0) |
| `mouthPucker` | lip corners + `lip.T`, `lip.B` | corners (∓0.006, −0.008, 0); `lip.T/B` (0, −0.006, 0) |
| `mouthFunnel` | lip corners + `lip.T` | corners (∓0.003, −0.008, 0); `lip.T` +Z 2 mm |
| `mouthLeft` / `mouthRight` | `lip.T`, `lip.B`, `lips.L/R`, corners | translate (±0.006, 0, 0) |
| `mouthUpperUp_L/R` | `lip.T.L/R.001` | translate (0, 0, +0.005) |
| `mouthLowerDown_L/R` | `lip.B.L/R.001` | translate (0, 0, −0.005) |
| `mouthDimple_L/R` | lip corners | translate (±0.004, 0, +0.003) |
| `mouthPress_L/R` | lip corners | translate (∓0.002, 0.003, −0.002) |
| `mouthShrugUpper` | `lip.T` | translate (0, 0, +0.004) |
| `mouthShrugLower` | `lip.B`, `chin` | `lip.B` +Z 4 mm, `chin` −Z 2 mm |
| `mouthRollUpper` / `mouthRollLower` | `lip.T` / `lip.B` | translate (0, +0.003, 0) |
| `browInnerUp` | `brow.T.L/R.003`, `brow.B.L/R.003` | translate (0, 0, +0.006) |
| `browOuterUp_L/R` | `brow.T.L/R.001`, `brow.B.L/R.001` | translate (0, 0, +0.006) |
| `browDown_L/R` | `brow.T.L/R.001–.003`, `brow.B.L/R` | translate (0, 0, −0.004); inner segments −0.006 |
| `eyeBlink_L/R` | `lid.T.L/R.002` (Primary), `lid.B.L/R.002` | `lid.T.*` −Z 10 mm; `lid.B.*` +Z 4 mm |
| `eyeWide_L/R` | `lid.T.L/R.002`, `lid.B.L/R.002` | `lid.T.*` +Z 6 mm; `lid.B.*` −Z 3 mm |
| `eyeSquint_L/R` | `lid.B.L/R.002`, `lid.T.L/R.002` | `lid.B.*` +Z 5 mm; `lid.T.*` −Z 2 mm |
| `eyeLookUp_L/R` | `eye.L` / `eye.R` | translate (0, 0, +0.085) |
| `eyeLookDown_L/R` | `eye.L` / `eye.R` | translate (0, 0, −0.085) |
| `eyeLookOut_L` / `eyeLookIn_L` | `eye.L` | translate (+0.095, 0, 0) / (−0.095, 0, 0) |
| `eyeLookOut_R` / `eyeLookIn_R` | `eye.R` | translate (−0.095, 0, 0) / (+0.095, 0, 0) |
| `cheekSquint_L/R` | `cheek.T.L/R.001` | translate (0, 0, +0.006) |
| `cheekPuff` | `cheek.T.L/R.001`, `cheek.B.L/R.001` | translate (±0.006, 0, 0) |
| `noseSneer_L/R` | `nose.002`, `nose.L/R.001` | `nose.002` +Z 5 mm; wings +Z 3 mm |
| `tongueOut` | `tongue` (+ `tongue.001–.003`) | translate (0, −0.020, 0) |

Notes:
- `teeth.B` and `tongue_master` are children of `jaw_master`, so a jaw open already
  carries the lower teeth and the tongue; no separate entry is needed.
- The head pose in `face_gnm.npz` (`rotations`, neck/head joints) is not an expression —
  it belongs to the armature's head bone, not to the face controls.
- `eyeLook*`: ARKit's "Out" is away from the nose; for the left eye (+X side) that is
  +X, for the right eye it is −X. `eyes` moves both aim targets at once if per-eye
  weights are equal.

## 4. Applying a control motion from Blender Python

All controls are unconnected, so both channels work. With `R_rest` =
`bone.matrix_local.to_3x3()`:

- **translate** by world vector `d`: `pose_bone.location = R_rest⁻¹ · d`;
- **rotate** by world axis `a`, angle `θ`:
  `pose_bone.rotation_quaternion = R_rest⁻¹ · Rot(a, θ) · R_rest`.

The face controls are children of `ORG-face` / `master_eye.L/R` / `jaw_master` / etc.,
so their local transforms ride the head's animation automatically — no runtime head-pose
term. Verified on the generated rig in Blender 5.3: `jaw_master` +X 20° → `chin`
(0,−0.152,1.739)→(0,−0.100,1.717); `brow.T.L.002` +Z 8 mm → control head z 1.926→1.934;
`lid.T.L.002` −Z 8 mm → head z 1.902→1.894; `lip.T.L.001` +(0.004,0,0.006) → corner
(0.020,−0.166,1.815)→(0.024,−0.166,1.821); `eyes` +Z 60 mm → `ORG-eye.L` tail
1.894→1.899; `eyes` +X 60 mm → tail x 0.052→0.056.

Bare metarig fallback (no Super Face): the same names exist as connected deform bones —
translate only the 28 free ones (`lid.T.L/R`, `brow.B.L/R`, `brow.T.L/R` roots via
`cheek.B.*`, `lip.T/B.L/R`, `cheek.T.L/R`, `nose`, `jaw`, `tongue`, `teeth.T/B`,
`eye.L/R`, `ear.L/R`, `temple.L/R`, `forehead.*`, `face`) and use rotation for the rest.

## 5. Implementation (landed)

- **Mapping table as data**: `models/face/rigify_face_map.json` (schema
  `rgbmocap.rigifyface/1`, installed to `<root>/models/face/`): `entries` of
  `{arkit, kind: "translate"|"rotate", control, vec|axis+degrees}`; entries whose ARKit
  name ends `_L` are mirrored to `_R` at load time (control `.L`→`.R`, translation x
  flips, rotation axis `(x, y, z)` → `(x, -y, -z)`).
- **Applier**: `native_engine/tools/rigify_face.py` (installed to `engine/`):
  `has_rigify_face(armature)` (detects `jaw_master`, `lid.T.L.002`, `brow.T.L.002`) and
  `apply_rigify_face(armature, arkit_path, map_path, frame_offset)` — sums the
  contributions per control per frame from the ARKit track (which `face_track` has
  already stabilised; the applier does not smooth it again), converts armature-space
  motion to the bone's rest
  frame (`location = R_rest⁻¹·d`, `rotation = R_rest⁻¹·R_world·R_rest`) and
  `keyframe_insert`s location + rotation_quaternion for every mapped control.
  `blend_export_scene.py` calls it for each imported armature (character or body) when
  the bundle has `face_arkit.json` and `rigify_face_map.json`; the scene property
  `RGBMoCap face` reports `Rigify face N controls`.
- **Standalone use**: `engine/rigify_face_apply.py` —
  `blender -b character.blend --python rigify_face_apply.py -- --arkit face_arkit.json
  --map rigify_face_map.json [--armature NAME] [--offset 0] [--save]` keys the active
  (or named) Rigify Human armature in an open .blend.
- **Bundle**: the server passes `--rigify-map <root>/models/face/rigify_face_map.json`
  to `blend_bundle`, which stages `rigify_face_map.json` into the bundle (so it ships in
  the zip) and embeds the table under `rigify` in `arkit_mapping.json`.
- Verified on the server's Blender 5.3 with the generated Human rig and the 1nk
  `face_arkit.json` (190 frames): 36 controls keyed; frame 5 (jawOpen 0.67) `jaw_master`
  quaternion gives ≈14.5° about X and `chin` (0,−0.152,1.739)→(0,−0.115,1.721); frame
  101 (eyeBlink 1.0) `lid.T.L.002` z 1.902→1.890 (down 12 mm); neutral frame 61 back at
  rest.
- **Temporary test option** `rigify_rig` (export dialog checkbox "Export Rigify skeleton
  (test)", POST/GET `/export`, `--rigify-rig`): `blend_export_scene.py` generates the
  Rigify Human rig (`rigify_face.build_rigify_human`: enables the bundled add-on, metarig
  → `generate_rig`, metarig removed, rig object `Rigify` in a `Rigify` collection),
  finds the first actor's head bone (`head_bone_of`: exact `head`/`頭`, else the shortest
  name containing `head` that is not an end/tip helper — `J_Bip_C_Head` for a VRM, `head`
  for the SMPL body rig), places its `ORG-spine.006` (head joint) on that head at the
  first frame, scales the rig to the character's height (head joint to lowest bone) so
  the control layout sits on the face, yaws it toward the camera, keys its face controls
  from `face_arkit.json`, and records `RGBMoCap rigify` on the scene. Verified on the
  ai-harness VRoid export: rig at `(0.014, 2.701, -0.317)`, yaw 179.7° (facing the
  camera), scale 0.775, `ORG-spine.006` world `(0.014, 2.72, 1.064)` = the character's
  `J_Bip_C_Head`; 36 face controls keyed straight from the stabilised track
  (`jawOpen` 0.39 at frame 200 → `jaw_master` 8.6°; blink frame 126 → `lid.T.L.002`
  local y -10 mm); directions match the per-control probe above.

## 6. Limits and calibration

- The Rigify face is a control cage, not blendshapes: `mouthRoll*`, `mouthDimple`,
  `cheekPuff`, `noseSneer` are approximations by moving a few controls, and there are
  no separate upper/lower lip roll or nostril controls.
- Magnitudes above are geometric first guesses from the GNM head size and the Rigify
  control rest positions; tune per character (render the character's face next to the
  GNM head and adjust the table).
- A data-driven calibration is possible: regress the GNM expression basis's per-channel
  vertex displacement (`gnm_head.npz`) onto the Rigify control displacements (each
  control's 3-D translation plus `jaw_master`/`eyes` rotations), the same way
  `tools/map_analysis.py` fitted the 24 `face::Params` to the 68 OpenXR channels. The
  character mesh's skin weights then decide how closely the look follows the GNM head.
- The face controls deform the mesh only when the character mesh is skinned to the
  generated rig (a Rigify Human character already is).
