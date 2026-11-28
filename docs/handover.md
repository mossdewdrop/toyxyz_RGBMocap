# Handover — 2026-11-28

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
check.cmd                                   :: every check (100 at handover)
check.cmd check_fbx_cpp.py                   :: one check
```

- Give `check.cmd` an **absolute path**, and do not rely on the working directory: from the
  wrong place it exits 0 without running anything, which reads as a pass.
- Scratch goes to `.tmp\` (disposable). The suite copies the recorded project into `projects\`.
- The checks read executables from `native_engine\build_gpu\Release\`, so a build is required
  before the suite means anything.

## State at handover

- **100 checks, all passing.** `check.cmd` runs `check_*_cpp.py` (the port) plus
  `check_*_import.py` (Blender read-back of what the export wrote).
- `dist/` is installed from the same build; every shipped engine binary is byte-identical to
  `build_gpu/Release`, the front end is `dist/bin/mocap_server.exe`.
- The Round-2 port is complete: A1/A3/A4 (FlowHMR), B1–B5 (retarget), C1–C3 (face). A2 was
  measured and closed as not transferable.
- The parity reference (`_legacy_python`) was re-synced to upstream `5a9726c` for every
  torch-free module the checks use; five modules stay as this tree's own torch-eviction fork
  because upstream's versions call `torch` (`flow_correction`, `flow_export`, `flow_placement`,
  `models`, `person_tracking`).

## Open work, in priority order

### 1. The retargeted take lifts the character off the floor — **a defect, not a tolerance**

With Anna retargeted from the recorded take, the lowest non-root bone starts at **0.2146 m**
against a **0.126 m** bind (88 mm high) and rises to **0.3842 m**, staying there, while the
source's feet leave the floor by at most 137 mm and come back. Confirmed twice — the probe's
forward kinematics and a Blender import of the same BVH agree to the digit.

The legs are not reproducing the source's knee flexion: hip-to-ankle extension rises
monotonically (0.522 → 0.669 m) where the source dips then recovers (0.570 → 0.564 → 0.694,
scaled by the retarget's 0.8168).

Ruled out so far: root placement (it is anchored to `root_rest + scaled displacement`), the
inferred map's duplicated `Spine1`/`Spine2` slot (the legs hang from `Hips`, the root). The
inference map is still wrong on its own account — `rig_infer` maps two spine slots to one bone,
leaves both toe slots unmapped at confidence 0, and returns finger slots at 0.6 with duplicates.

Next: compare the knee flexion angle (`UpLeg → Leg` against `Leg → Foot`) on both sides per
frame. If the character's is a scaled or rest-displaced version of the source's, the
delta-from-rest transfer for legs is wrong in its axis or its rest reference.
`check_retarget_rig_cpp.py` does not catch this because it compares BVH against FBX — two
readers sharing one convention — not source against character.

### 2. No sole gate exists (`check_retarget_soles_cpp.py`)

B4's "whole-body sole penetration ≤ 2 mm" is asserted only for the FBX bind. A bone-relative
probe measures it, but against a take that floats a third of a metre any threshold would measure
nothing, so nothing was added. Blocked on item 1.

### 3. SAM's inference is not reproducible across runs

`sam_tokens` on *identical* frames and boxes moves `tokens` by 0.22–0.54 and hand boxes by
0.026 px; the reconstruction moves ~0.33° in `rot6d` and 1.2 mm in `trans`. Ruled out by
measurement: the cuDNN plan, CUDA-graph capture, cuBLAS workspace, backend fallback. The decode
and the camera are bit-identical. Naming the kernel needs a profiler — the Nsight install here
is 2019.5.2, far older than the driver.

### 4. C1c: the face stage is unvalidated

The only face clip in either tree is a screen recording of the application's own window, so the
landmarker confabulates geometry on it (MediaPipe finds no face anywhere in it). Everything the
round landed in `face_track` is gated on contract, not on values. **Needs a real frontal
close-up**: a few seconds, face ≥ ~200 px, ideally a blink and a jaw opening.

### 5. VMD export and B6's built-in character cards

Neither is written. Upstream's VMD exporter runs inside Blender against a **PMX** rig, and the
additional-transform grants and root-cancellation bones are what make the file animate
correctly — a container without them loads and animates wrongly. Needs a PMX character and the
PMX side of the character path.

## Environment facts worth knowing

- **The card is 8 GiB.** SAM (5.3 GiB) and VGGT (5.7 GiB) do not both fit; the pipeline loads
  them one after the other. Watch for provider fallbacks under pressure.
- **`.gitattributes` is `* -text`** — bytes are stored verbatim and line endings differ per
  file (many sources are CRLF, most Python is LF). When editing with a script, preserve each
  file's own ending: a whole-file flip shows up as thousands of changed lines and obscures the
  real diff. `Path.read_text()` will convert CRLF to LF and `write_text()` writes CRLF back.
- **`_legacy_python/` has no git history to fall back on.** The pre-re-sync copies of the modules
  that changed are in `.tmp/resync/legacy_backup/` — which disappears with `.tmp`.
- **Blender is located by `native_engine/tools/blender_path.py`**, which mirrors `src/blender.cpp`.
  On this machine it resolves to `D:\SteamLibrary\steamapps\common\Blender\blender.EXE` (5.0).
  Use that function rather than re-implementing a search: a check that cannot find Blender the
  way the application does reports "not configured" and skips, which says nothing about the
  machine.
- **ONNX Runtime** is `sdk/onnxruntime` (recorded in the CMake cache as `ORT_DIR`).
- **The probes behind the numbers in this document** live in `.tmp/resync/*.py` — `measure_detect`,
  `measure_sam`, `probe_retarget_soles`, `lowest_noroot` (Blender) and the line-ending-safe edit
  scripts. They are disposable; re-create from the doc if `.tmp` is gone.
- `native_engine/.tmp_face_track_backup.cpp` is an untracked leftover from earlier work. Nobody
  has claimed it; delete or keep deliberately.

## Conventions this tree holds to

- A check either measures and prints its number, or skips cleanly (exit 0) when its fixture is
  absent. Passing silently is not acceptable.
- Limits next to constants say what was measured and why the bound is that number; ruled-out
  hypotheses are recorded rather than deleted, so the next attempt starts past them.
- Nothing is claimed as "done" without a gate, and a gate the plan promises but nobody wrote is
  better recorded as missing than assumed.
