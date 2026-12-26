# Blender integration

How the native application hands a take to Blender, what is already there, and
what is still missing. This file is the design record; the code follows it.

## Scope

"Blender integration" is four separate pieces. They are listed in the order they
will be built, smallest first.

| # | Piece | Reference source | State |
|---|-------|------------------|-------|
| 1 | **FBX motion** — skeleton, bind pose, hips translation, per-bone rotation curves | `fbx_writer.py`, `fbx_export.py` | **Done** (`fbx_writer.cpp`, `export_flow.cpp`) |
| 2 | **BVH motion** — plain skeleton or 3ds Max Biped flavour | `export.py`, `bvh_*` | **Done** (`export_bvh.cpp`, `mixamo.cpp`) |
| 3 | **Camera animation inside FBX** — optional `animate_camera`, `translation_scale` | `fbx_export.py` | **Missing** |
| 4 | **`.blend` project bundle** — skeleton + video background + baked camera, one file per person | `blend_export*.py`, `blend_support.py` | **Done** (`blend_bundle.cpp`, `blend_export_scene.py`, `GET /blend.zip`) |
| 5 | **Whole-scene `.blend`** — every checked person in one shared world, optionally with their surfaces | `blend_multicam*.py` | **Done**, single-camera flavour (`--cast`, `--mesh`) |
| 6 | **Character import + retarget** — bring a rig (FBX/PMX), retarget the motion, pack textures, export FBX/PMX/VMD | `character_*.py` | **Done** (`rig_import`, `retarget_rig`, `export_character_mesh`, `character_glb`; the rig lives in the shared `characters/` library, each project keeps its take) |

Pieces 1 and 2 ship in `dist/` today and are covered by `check_fbx_cpp.py`,
`check_fbx_export_cpp.py`, `check_mixamo*_cpp.py` and `check_full_chain_cpp.py`.

## Language boundary (decided)

The engine stays C++. **The Blender-side scene builders stay Python**, because
they execute *inside* Blender and use `bpy` — the interpreter, the maths types
(`mathutils`) and the FBX importer all come from Blender itself. The application
therefore never needs a Python installation of its own, and nothing in the
reconstruction, correction or export chain becomes Python again.

Concretely:

* the C++ side assembles a **bundle folder** and starts Blender;
* Blender runs one shipped script (`engine/blend_export_scene.py`) against that folder;
* progress comes back on stdout as `@@BLEND@@{json}` lines;
* the C++ side verifies the produced file and reports it like any other stage.

No third-party Python packages are imported by those scripts — only `bpy`,
`bmesh`, `mathutils`, the standard library and `numpy` (which Blender bundles).

## Bundle layout

One bundle folder per export, inside the project (`blend/`, rebuilt on every run):

```
<bundle>/
  animation.fbx        the retargeted skeleton, from piece 1
  animation_00N.fbx    one per person, when the bundle is a whole scene
  body.fbx   / body_00N.fbx  the body's own rig, when the surface is included
  actor_00N.npz        surface, weights and bone names, when the surface is included
  video.mp4            hard link to the source clip when the format includes it
  camera.npy           (frames, 4, 4) world-to-camera, Y-up scene, optional
  face_arkit.json      ARKit-52 weights per frame, when the face stage ran
  arkit_mapping.json   ARKit weight -> source channels (GNM OpenXR or the 24
                       face channels) and -> target shape key per character/head;
                       plus the `rigify` table when rigify_face_map.json is staged
  arkit_mapping.csv    the same relationship table as one row per weight
  rigify_face_map.json ARKit-52 -> generated Rigify Human face controls (staged
                       from models/face/; drives a Rigify face rig in the scene)
  gnm_head.pc2         GNM Head v4 vertex cache, when the GNM head was asked for
  blend-job.json       everything the scene script may not infer:
                       fps, width, height, frames, prepend_tpose,
                       world_to_camera, K, camera_track, camera_mode, target,
                       scene, mesh, actors[{name, color, fbx, first, end,
                       geometry}], face_arkit, face_head, gnm_head, rigify_rig
```

`blend-job.json` mirrors the reference's job file field for field plus the `actors`
list a cast needs, so a bundle written by either implementation builds the same
scene. The rigs, the surface, the binder json and `gnm_head.npz` (the canonical
per-frame vertices the PC2 is built from) are consumed by the builder and deleted;
`video.mp4`, the `.blend`, `face_arkit.json`, `arkit_mapping.*` and
`gnm_head.pc2` ship in the zip.

**GNM head** (`gnm_head` export option): `blend_bundle --gnm-head --gnm-model
<gnm_head.npz>` computes the GNM Head v4 mesh per frame (template + identity +
expression, canonical template orientation — the same vertices the viewer's
`/gnm/head` serves) into `gnm_head.npz`; the scene builder lays it on the body's
head the way the viewport does (up from hips to head, front from the shoulder
line, head size from the body height, shifted right of the head bone by the
layout offset, `workspace.gnmHead`), writes the world-space vertices to
`gnm_head.pc2` and gives the mesh a Mesh Cache modifier playing that cache. The
object is named `GNM head`.

The surface is the model's rest shape with the model's own skin weights, and it is
deformed by an Armature modifier, one vertex group per bone — a normal skinned
character, not a point cache. It binds to the **body rig**, not to the retargeted
skeleton: the retargeter solves joint *positions*, so its bone orientations drift
from the model's and a surface bound to it would deform with those errors. The body
rig carries the same 52 bone names and hierarchy, so the project stays retargetable.
Measured against the exact surface the viewer previews, the skinned body stays
within 1 mm mean (26 mm worst at a fast finger) over the same take.

## Invocation

```cmd
blender --background --factory-startup --disable-autoexec --threads 3 ^
        --python-exit-code 1 --python engine\blend_export_scene.py -- <bundle>
```

* `--factory-startup` so a user's add-ons cannot change the result,
  `--disable-autoexec` so nothing in a start file runs code, `--threads 3` matching
  the reference's budget.
* `--python-exit-code 1` turns an uncaught script error into a failed stage
  instead of a silent success.
* The builder script installs beside the stages (`engine/blend_export_scene.py`):
  it runs inside Blender's own interpreter, so it travels as data.
* Blender is located by `native_engine/src/blender.cpp`, in this order:
  1. `RGB_MOCAP_BLENDER` (this project's name) or `RGBMOCAP_BLENDER` (the
     reference's), set in `.env` or in the process environment — either the
     `blender.exe` itself or the folder holding it;
  2. `<root>/tools/blender/blender.exe` — a portable runtime unpacked beside the
     application;
  3. `<root>/blender/blender.exe`;
  4. `blender.exe` on `PATH`;
  5. the usual install folders (`C:/Program Files/Blender Foundation`,
     `C:/BlenderLauncher/Blender/stable`).
  When none is found the export names what to provision, `/api/health` reports
  `tools.blender.ready = false`, and the export dialog keeps the Blender format
  disabled with that explanation.

## Deployment

The Blender path is a **deployment** decision: the browser never sets it and there
is no page setting for it. A server image picks one of:

1. **Bundled runtime (recommended).** Unpack a portable Blender 4.5+ into
   `<install>/tools/blender/` so `tools/blender/blender.exe` exists. Nothing else to
   configure: no `PATH`, no environment, and the version is pinned by the image.
2. **`.env` override.** Set `RGB_MOCAP_BLENDER` to the executable or its folder in
   `<install>/.env` (see `docs/configuration.md`); a container or service manager
   can set the same variable in the process environment instead, which wins over the
   file. Either way it beats the bundled copy, which is how a shared Blender
   elsewhere on the machine is used.
3. `blender.exe` on `PATH`, because Blender was installed machine-wide.

Blender runs headless (`-b`): no display, no GPU, and it writes only inside the
project's staging folder, which needs a writable temp directory and roughly 1 GB
while the video copy is in place. The `.blend` format follows the Blender version,
so pinning the image's Blender pins the files users get. The job queue serialises
Blender, so one server runs one build at a time.

Verify provisioning without opening the page:

```cmd
curl http://127.0.0.1:8765/api/health
{"tools": {"blender": {"ready": true, "path": "...\\tools\\blender\\blender.exe"}}}
```

## Scene the scripts build

Matches `blend_export_scene.py` so both implementations open the same file:

1. Empty factory scene; metric units, scale 1; `fps` and `fps_base` from the take.
2. Import each actor's FBX (`automatic_bone_orientation=False`,
   `use_prepost_rot=True`, `ignore_leaf_bones=True`); expect exactly one armature
   per person, shown in front with octahedral bones. A cast puts the skeletons in
   *Reference skeletons* and the bodies in *Animated bodies*.
3. When the surface is included, one mesh object per person built from its rest
   vertices and faces, with the model's weights written into one vertex group per
   bone, an `ARMATURE` modifier pointing at that person's rig, parenting, smooth
   shading and the colour from `people.json`. The actor's rig is then the body rig
   (same names, the actor's own rest pose), so bones move the surface exactly as the
   viewer does; without a surface the retargeted skeleton is imported as before.
4. Camera object with the reference's two conversions applied — FBX Y-up to
   Blender Z-up, and OpenCV (+Z forward, +Y down) to a Blender camera:
   `matrix_world = YUP_TO_ZUP @ world_to_camera.inverted() @ DIAG(1, -1, -1, 1)`.
   A cast uses the shared scene camera the placement was solved against, which is
   one static transform (and still plays the clip as a background).
5. Optional camera track: one keyframe per frame with quaternion sign continuity,
   `LINEAR` interpolation, plus a key at frame 0 when a T-pose is prepended.
6. Intrinsics: `lens = fx * 36 / width`, horizontal sensor 36 mm, pixel aspect from
   `fx / fy`, `shift_x`/`shift_y` from the principal point, clip 0.01–10000.
7. Video background: the clip loaded as a camera background image with
   `display_depth='BACK'`, `frame_method='FIT'`, auto refresh, the frame window set
   from the take — saved as a relative `//video.mp4` path so the bundle is portable.
8. Scene custom properties `RGBMoCap video start` / `camera` / `video` (`surface`
   when meshes are included), viewports switched to the camera with floor/axis
   overlays off, armature selected, playhead on the first frame, then
   `save_as_mainfile`.

## Failure handling and limits

* Every input is stamped (size + mtime) before the bundle is built and re-checked
  after Blender exits; a changed input fails the export instead of producing a
  half-consistent file.
* The `.blend` is written to `<name>.blend.partial` and renamed only on success;
  a failed run leaves the previous export untouched.
* The zip is a route of its own (`GET …/blend.zip`) and is gated by
  `check_project_admin_cpp.py`: 404 before a bundle, an empty bundle refused, and the packed
  members' names (a nested path included) and bytes matching the folder while the temporary
  archive is removed once it has been streamed.
* Bounded reads: bundle metadata ≤ 4 MB, ≤ 4096 rows per request, one Blender
  process at a time (it is a stage, so the job queue serialises it).
* Progress: `@@BLEND@@` lines with `current`/`total`/`message` are mapped onto the
  existing stage progress, so the console and the sidebar progress bar show
  "Importing source animation", "Baking camera animation", "Saving portable
  Blender project".

## Options (export dialog)

| Option | Reference field | Piece |
|--------|-----------------|-------|
| Format: BVH / FBX / Blender project | `format` | 1, 2, 4 |
| BVH profile: Generic / 3ds Max Biped | `profile` | 2 |
| T-pose before motion | `prepend_tpose` | 1, 2, 4 |
| Place at origin | `place_at_origin` | 1, 2 |
| Symmetric rest pose | `symmetric_rest` | 1, 2 |
| Animated camera | `animate_camera` | 3, 4 |
| Camera movement scale | `translation_scale` | 3, 4 |
| Include the skinned mesh | `mesh` (`include_mesh` in the reference UI) | 5 |
| All people in one project | `scene` | 5 |
| MMD model (PMX path) + **Export VMD** | — the reference wrote the VMD from Blender | 6 |
The reference ties "whole scene" to its MAMMA model, where every actor comes from a
separate clip and the scene carries one camera per view. This port has no MAMMA, so
the scene is built from the checked people of the *same* take: one shared camera, one
timeline, one skeleton and (optionally) one baked surface per person. A checked row
whose take was never reconstructed is left out rather than failing the export, and
with a single person the option yields the ordinary single-take project.

## Validation

* **1** — `check_fbx_cpp.py` diffs the writer against `mocap/fbx_writer.py` node by
  node; `check_fbx_export_cpp.py` forward-kinematics the BVH and the FBX
  independently and requires the 52 joint positions to agree to 5e-5 m.
* **2** — `check_mixamo*_cpp.py`, `check_bvh_cpp.py`, `check_export_flow_cpp.py`.
* **4, 5** — `check_workspace_cpp.py` asserts the dialog's format switch (BVH
  profile disabled, Blender project enabled, the two project options enabled only
  for that format); `check_export_settings_cpp.py` asserts the stored settings and
  their validation. Building an actual `.blend` needs Blender, so it is verified by
  hand with `native_engine/tools/dev_blend_probe.py`, which opens the result and
  reports the objects, the vertex groups and modifier, how far each body sits from
  its skeleton (≈ 3 cm), and — given `motion_vertices.f32` — how far the skinned
  body is from the exact surface (≈ 1 mm mean, 26 mm worst).
* **3** — still missing, and nothing depends on it: the bundle's camera lives in
  the `.blend` itself.
* **6** — the VMD is not a format in the list but a button of its own, because it needs a
  PMX the user picks and it does not go through the export job:
  `check_vmd_route_cpp.py` drives the route, `check_vmd_export_cpp.py` re-reads the file, and the
  dialog's own selftest (`check_workspace_cpp.py`, `?selftest=export`) asserts the row exists and
  that an empty PMX path is reported without asking the server. The row also says when the file is
  out of date — the receipt's `inputs`/`stale`, the contract the character take has — because a
  VMD still loads in MMD after the take is re-exported or the face stage re-run, and silently
  animates what it was built from. MMD itself is not available here, so facing, the ±Z handedness
  and how the expressions look stay unverified.

## Effort

| Piece | Estimate |
|-------|----------|
| 3 — camera animation in FBX | ~1 day |
| 4 — single-person `.blend` | **Done** |
| 5 — whole-scene `.blend` | **Done** |
| 6 — character import + retarget — **Done** (shared `characters/` library, per-project takes) |
