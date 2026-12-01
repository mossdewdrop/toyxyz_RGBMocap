"""End-to-end check: the C++ `correct_flow` against the FlowHMR correction chain.

Both sides get the same synthetic prediction and SMPL-H model, then the published
rotations and root path are compared. This mirrors the numeric core of
`mocap/flow_correction.run` without its project bookkeeping.

usage: runtime/python.exe native_engine/tools/check_correct_flow_cpp.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "correct_flow.exe"
FPS = 30.0
# The probes are the tight assertion: the surface sampling and the contact
# evidence have to agree exactly. The published motion is an end-to-end pass
# through the pose planner, whose plan agrees to a few millimetres and whose
# stiff knee IK turns that into degrees — the same envelope `check_correct_cpp`
# uses for its end-to-end pass.
PROBE_LIMIT = 1e-6   # metres
ROOT_LIMIT = 2e-2    # metres
ANGLE_LIMIT = 15.0   # degrees


def synthetic_prediction(rng: np.random.Generator, frames: int) -> dict:
    angles = Rotation.random(52, random_state=int(rng.integers(1 << 30))).as_rotvec()
    local = np.empty((frames, 52, 3, 3), np.float32)
    for frame in range(frames):
        angles = angles + rng.normal(scale=0.02, size=(52, 3))
        local[frame] = Rotation.from_rotvec(angles).as_matrix()
    from mocap import smpl_numpy

    rot6d = smpl_numpy.matrix_to_rot6d(local).astype(np.float32)
    shapes = rng.normal(scale=0.3, size=(1, 1, 16)).astype(np.float32)
    trans = np.cumsum(rng.normal(scale=0.01, size=(1, frames, 3)), axis=1).astype(np.float32)
    return dict(rot6d=rot6d.reshape(1, frames, 52, 6), shapes=shapes, trans=trans,
                foot_contacts=contacts(frames))


def contacts(frames: int) -> np.ndarray:
    """A plausible stance schedule: alternating feet, with soft edges."""
    values = np.full((1, frames, 4), 0.04, np.float32)
    half = frames // 2
    values[0, :half, 0:2] = 0.95
    values[0, half:, 2:4] = 0.95
    return values


def python_chain(model_path: Path, prediction: dict, preset: str, manual=None):
    from mocap import smpl_numpy
    from mocap.correction import correct_arrays
    from mocap.flow_correction import SoleGeometry, contact_probabilities
    from mocap.flow_export import proper_rotations

    params = dict(prediction)
    frames = params["rot6d"].shape[1]
    body = smpl_numpy.Model(model_path)
    local = proper_rotations(smpl_numpy.rot6d_to_matrix(params["rot6d"][0, :, :22]))
    quat = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(
        frames, 22, 4)[..., [3, 0, 1, 2]].astype(np.float32)
    geometry = SoleGeometry(body, params["shapes"].reshape(1, 16))
    roots = params["trans"][0] + geometry.rest[0]
    probabilities = contact_probabilities(params, frames)
    probes = geometry.sample(roots, quat)[0]
    reference_probes = probes
    out_root, out_quat, report = correct_arrays(
        geometry.rest[:22], roots, quat, probes, probabilities, FPS, floor=None, preset=preset,
        pelvis_offset=0.0, mode="flat", foot_enabled=True, contact_ranges=manual)
    matrices = Rotation.from_quat(out_quat[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(
        frames, 22, 3, 3)
    from mocap.correction import prepare_contacts
    from mocap.foot_contacts import segment_ranges

    after = geometry.sample(out_root, out_quat)[0]
    # The plan has to see the same manual timing, or the diagnosed anchors and the
    # sole heights would describe the automatic contacts instead.
    plan = prepare_contacts(probes, probabilities, FPS, floor=None, preset=preset, mode="flat",
                            contact_ranges=manual)
    active, anchors = plan[0], plan[1]
    heights_before = probes[..., 1].reshape(frames, 2, 2).min(2)
    heights_after = after[..., 1].reshape(frames, 2, 2).min(2)
    levels = np.full_like(heights_before, report["floor"])
    sole_before = float(np.abs(heights_before[active] - levels[active]).mean()) if active.any() else 0.0
    sole_after = float(np.abs(heights_after[active] - levels[active]).mean()) if active.any() else 0.0
    # The report's `automatic_ranges` always describe the automatic contacts, even
    # when manual timing drove the plan.
    automatic_plan = plan if manual is None else prepare_contacts(
        probes, probabilities, FPS, floor=None, preset=preset, mode="flat")
    automatic = segment_ranges(automatic_plan[5])
    from mocap.contact_trajectory import diagnostic_plan, support_weights
    diagnosis = diagnostic_plan(plan[1], support_weights(probes, plan[0], FPS), plan[5])

    rot6d = params["rot6d"].copy()
    trans = params["trans"].copy()
    if report["contacts"]:
        for joint in (1, 2, 4, 5, 7, 8):
            rot6d[0, :, joint] = matrices[:, joint, :, :2].reshape(frames, 6)
        trans[0] = (out_root - geometry.rest[0]).astype(np.float32)
    return (rot6d, trans, report, reference_probes,
            (sole_before, sole_after, automatic, diagnosis))


def compare(actual: dict, expected, joints) -> tuple[float, float]:
    from mocap import smpl_numpy

    root_error = float(np.abs(actual["trans"] - expected[1]).max())
    left = Rotation.from_matrix(
        smpl_numpy.rot6d_to_matrix(actual["rot6d"][0, :, joints].reshape(-1, 6)).reshape(-1, 3, 3))
    right = Rotation.from_matrix(
        smpl_numpy.rot6d_to_matrix(expected[0][0, :, joints].reshape(-1, 6)).reshape(-1, 3, 3))
    angle = float(np.rad2deg((left.inv() * right).magnitude().max()))
    return root_error, angle


def run(name: str, frames: int, preset: str, rng: np.random.Generator, manual=None) -> bool:
    from mocap.models import BY_KEY

    model_path = Path(BY_KEY["smplh"].path)
    prediction = synthetic_prediction(rng, frames)
    ranges = manual
    expected = python_chain(model_path, prediction, preset, ranges)
    work = Path(tempfile.mkdtemp(prefix="correct_flow_"))
    np.savez(work / "flow_prediction.npz", **prediction)
    arguments = [str(EXE), "--model", str(model_path),
                 "--prediction", str(work / "flow_prediction.npz"),
                 "--out", str(work / "corrected_initial.npz"),
                 "--probes", str(work / "probes.npz"),
                 "--report", str(work / "report.json"),
                 "--preset", preset]
    if ranges is not None:
        # The only input of the manual path is the saved record, so it is written
        # exactly as the server writes it, with the stamp of this prediction.
        from mocap.foot_contacts import save_edit

        stamp = (work / "flow_prediction.npz").stat()
        save_edit(str(work), "initial", ranges,
                  {"frames": frames, "fps": FPS,
                   "sources": {"flow_prediction.npz": [stamp.st_size, stamp.st_mtime_ns]}})
        arguments += ["--project", str(work)]
    process = subprocess.run(arguments, capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: correct_flow failed: {process.stderr}")
    for line in process.stdout.strip().splitlines():
        print("  " + line)
    with np.load(work / "corrected_initial.npz") as archive:
        actual = {"rot6d": archive["rot6d"], "trans": archive["trans"],
                  "segments": archive["segments"].reshape(-1, 6),
                  "anchor_frames": archive["anchor_frames"],
                  "anchor_trajectory": archive["anchor_trajectory"],
                  "support_weights": archive["support_weights"],
                  "handoffs": archive["handoffs"].reshape(-1, 3)}
    with np.load(work / "probes.npz") as archive:
        probe_error = float(np.abs(archive["probes"] - expected[3]).max())
    record = json.loads((work / "report.json").read_text(encoding="utf-8"))
    report = expected[2]
    print(f"  reference: floor={report['floor']:.5f} contacts={report['contacts']} "
          f"segments={len(report['segments'])} y={report['max_root_y_offset_m']:.5f} "
          f"xz={report['max_root_xz_offset_m']:.5f} goal={report['max_contact_goal_error_m']:.5f}")
    joints = (1, 2, 4, 5, 7, 8)
    root_error, angle_error = compare(actual, expected, joints)
    segments_ok = len(actual["segments"]) == len(report["segments"])
    sole_before, sole_after, automatic, diagnosis = expected[4]
    diagnosis_ok = (
        np.array_equal(actual["anchor_frames"], diagnosis["anchor_frames"])
        and np.array_equal(actual["handoffs"],
                           np.asarray(diagnosis["handoffs"], np.int64).reshape(-1, 3))
        and np.abs(actual["anchor_trajectory"] - diagnosis["anchor_trajectory"]).max() <= 1e-6
        and np.abs(actual["support_weights"] - diagnosis["support_weights"]).max() <= 1e-6)
    expected_automatic = [[list(map(int, pair)) for pair in track] for track in automatic]
    # The after-heights come from the float32 published motion, so allow a micrometre.
    report_ok = (abs(record["contact_sole_height_before_m"] - sole_before) <= 1e-6
                 and abs(record["contact_sole_height_after_m"] - sole_after) <= 1e-5
                 and record["automatic_ranges"] == expected_automatic)
    ok = (probe_error <= PROBE_LIMIT and root_error <= ROOT_LIMIT
          and angle_error <= ANGLE_LIMIT and segments_ok and report_ok and diagnosis_ok)
    if ranges is not None:
        # The case only means something while the manual timing really moves the
        # motion away from the automatic contacts.
        automatic_reference = python_chain(model_path, prediction, preset)
        shift = float(np.abs(expected[1] - automatic_reference[1]).max())
        print(f"  {name}: manual timing moves the reference root by {shift:.4f} m")
        ok = ok and shift > 0.02
    print(f"  {name}: frames={frames} roots={root_error:.3e} m quats={angle_error:.4f} deg "
          f"probes={probe_error:.3e} m sole={record['contact_sole_height_before_m']:.6f}"
          f"/{sole_before:.6f}->{record['contact_sole_height_after_m']:.6f}/{sole_after:.6f} "
          f"ranges={record['automatic_ranges'] == expected_automatic} "
          f"diagnosis={diagnosis_ok} "
          f"segments={len(actual['segments'])}/{len(report['segments'])} "
          f"-> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    from mocap.correction import backend_available
    if not backend_available():
        # Nothing to diff against on this host: the compiled reference is the Windows build.
        print("  skipped: the correction reference runtime is only built for Windows")
        return 0
    rng = np.random.default_rng(823)
    ok = []
    ok.append(run("short take", 12, "normal", rng))
    ok.append(run("longer take", 40, "normal", rng))
    ok.append(run("strong preset", 24, "strong", rng))
    # The saved manual timing the browser writes: a correction-only re-run must
    # follow it instead of the automatic contacts.
    ok.append(run("manual contact timing", 24, "normal", rng,
                  manual=[[(0, 4), (8, 12)], [(5, 9)]]))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
