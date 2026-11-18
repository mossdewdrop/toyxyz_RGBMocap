"""Diff the C++ contact layer against `mocap/correction.py`.

Compares the flight detector, the stance runs it implies and the per-frame contact
strength, on synthetic sole tracks: a jump arc, a flat stance, a slow height drift
and a clip too short to hold a flight.

usage: runtime/python.exe native_engine/tools/check_correction_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mocap.contact_trajectory import (contact_offsets, free_follow_weights,  # noqa: E402
                                      material_slip, rolling_anchor, support_samples,
                                      support_weights)
from mocap.correction import (airborne_excursions, contact_strength, intervals,  # noqa: E402
                              prepare_contacts)
from mocap.correction_settings import PRESETS  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-12
# The reference stores the root shift as float32, and the banded solve uses LU
# where the C++ uses Cholesky, so the shift is only comparable at float32 scale.
SHIFT_LIMIT = 1e-6
FPS = 30.0


def probes_from(height: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Four sole samples per frame: two under each foot."""
    frames = len(height)
    out = np.zeros((frames, 4, 3))
    out[:, :, 1] = height[:, None] + rng.normal(scale=0.002, size=(frames, 4))
    # A slow sway keeps the horizontal speed under the planted-foot gate; an
    # independent per-frame jitter would fail stance on geometry alone.
    sway = 0.05 * np.sin(2 * np.pi * np.arange(frames) / max(1, frames))
    out[:, [0, 2], 0] = (sway - 0.04)[:, None]
    out[:, [1, 3], 0] = (sway + 0.04)[:, None]
    out[:, :, 0] += rng.normal(scale=0.002, size=(frames, 4))
    out[:, :, 2] = rng.normal(scale=0.002, size=(frames, 4))
    return out


def jump_arc(rng, frames=150) -> np.ndarray:
    height = np.zeros(frames)
    height[:40] = 0.0
    height[40:55] = np.linspace(0.0, 0.42, 15)
    height[55:75] = 0.42
    height[75:90] = np.linspace(0.42, 0.0, 15)
    return probes_from(height, rng)


def flat_stance(rng, frames=120) -> np.ndarray:
    return probes_from(rng.normal(scale=0.001, size=frames), rng)


def slow_drift(rng, frames=300) -> np.ndarray:
    return probes_from(np.linspace(0.0, 0.3, frames), rng)


def short_clip(rng) -> np.ndarray:
    return probes_from(np.zeros(3), rng)


def heel_toe_roll(rng, frames=120) -> np.ndarray:
    """The heel lifts and settles again while the toe stays planted."""
    heel = np.zeros(frames)
    heel[20:50] = np.linspace(0.0, 0.07, 30)
    heel[50:70] = 0.07
    heel[70:100] = np.linspace(0.07, 0.0, 30)
    probes = probes_from(np.zeros(frames), rng)
    probes[:, 0, 1] = heel + rng.normal(scale=0.0005, size=frames)
    probes[:, 1, 1] = rng.normal(scale=0.0005, size=frames)
    probes[:, 2:, 1] = rng.normal(scale=0.0005, size=(frames, 2))
    return probes


def run(name: str, probes: np.ndarray, segments: list, probabilities=None,
        preset: str = "normal", tolerance: float = LIMIT) -> bool:
    frames = len(probes)
    if probabilities is None:
        probabilities = np.where(probes[:, :, 1].reshape(frames, 4) < 0.05, 0.9, 0.05)
    work = Path(tempfile.mkdtemp(prefix="correction_"))
    # A synthetic "solved" track so the slip diagnostic has two sides to compare.
    after = probes.copy()
    after[:, :, 0] += 0.002
    after[:, :, 1] -= 0.003
    np.savez(work / "in.npz", probes=probes.reshape(frames, 12), fps=np.array([FPS]),
             probabilities=np.asarray(probabilities, np.float64).reshape(frames, 4),
             preset=np.array([preset]),
             after=after.reshape(frames, 12),
             segments=(np.asarray(segments, np.float64).reshape(-1, 3)
                       if segments else np.zeros((0, 3))))
    result = subprocess.run([str(EXE), "--contacts", "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe failed: {result.stderr}")
    print("  " + result.stdout.strip())
    with np.load(work / "out.npz") as archive:
        flight = archive["flight"].astype(bool)
        strength = archive["strength"]
        runs = archive["runs"].reshape(-1, 2)
        active = archive["active"].astype(bool)
        weights = archive["weights"]
        points = archive["points"]
        anchors = archive["anchors"]

    expected_flight = airborne_excursions(probes, FPS)
    expected_runs = np.asarray(intervals(expected_flight), np.int64).reshape(-1, 2)
    expected_strength = contact_strength([dict(start=s, end=e, foot=f) for s, e, f in segments],
                                         frames, FPS, preset)
    expected_active = prepare_contacts(probes, np.asarray(probabilities, np.float64)
                                      .reshape(frames, 4), FPS, preset=preset)[0]
    expected_weights = support_weights(probes, expected_active, FPS)
    expected_points = support_samples(probes, expected_weights)
    # The floor prepare_contacts infers before it builds the anchors.
    height = probes[..., 1].reshape(frames, 2, 2).min(2)
    supported = height[expected_active]
    floor = float(np.quantile(supported, .05)) if len(supported) else float(height.min())
    expected_anchors = expected_points.copy()
    for foot in (0, 1):
        for first, end in intervals(expected_active[:, foot]):
            expected_anchors[first:end, foot] = rolling_anchor(
                probes[first:end, 2 * foot:2 * foot + 2], expected_weights[first:end, foot], floor)
    flight_ok = np.array_equal(flight, expected_flight)
    runs_ok = np.array_equal(runs, expected_runs)
    stance_ok = np.array_equal(active, expected_active)
    error = float(np.abs(strength - expected_strength).max()) if frames else 0.0
    weight_error = float(np.abs(weights - expected_weights).max()) if frames else 0.0
    point_error = float(np.abs(points - expected_points).max()) if frames else 0.0
    anchor_error = float(np.abs(anchors - expected_anchors).max()) if frames else 0.0
    errors_ok = max(error, weight_error, point_error, anchor_error) <= tolerance

    plan = subprocess.run([str(EXE), "--contact-plan", "--input", str(work / "in.npz"),
                           "--out", str(work / "plan.npz")], capture_output=True, text=True)
    if plan.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe --contact-plan failed: {plan.stderr}")
    print("  " + plan.stdout.strip())
    with np.load(work / "plan.npz") as archive:
        plan_active = archive["active"].astype(bool)
        plan_handoff = archive["handoff"].astype(bool)
        plan_anchors = archive["anchors"]
        plan_support = archive["support"]
        plan_shift = archive["shift"]
        plan_floor = float(archive["floor"][0])
        plan_segments = archive["segments"].reshape(-1, 9)
        plan_offsets = archive["offsets"]
        plan_transition = archive["transition"].astype(bool)
        plan_follow = archive["follow"]
        plan_slip = archive["slip"]

    expected_plan = prepare_contacts(probes, np.asarray(probabilities, np.float64)
                                     .reshape(frames, 4), FPS, preset=preset)
    (expected_plan_active, expected_plan_anchors, expected_plan_support,
     expected_plan_shift, expected_plan_floor, expected_segments) = expected_plan
    from mocap.contact_trajectory import handoff_mask
    expected_plan_handoff = handoff_mask(expected_segments, frames)
    expected_rows = np.asarray([[s["foot"], s["start"], s["end"], *s["anchor"], *s["anchor_end"]]
                                for s in expected_segments], np.float64).reshape(-1, 9)
    plan_ok = (np.array_equal(plan_active, expected_plan_active)
               and np.array_equal(plan_handoff, expected_plan_handoff)
               and plan_segments.shape == expected_rows.shape)
    plan_anchor_error = (float(np.abs(plan_anchors - expected_plan_anchors).max())
                         if frames else 0.0)
    plan_support_error = (float(np.abs(plan_support - expected_plan_support).max())
                          if frames else 0.0)
    plan_shift_error = (float(np.abs(plan_shift - expected_plan_shift).max())
                        if frames else 0.0)
    plan_segment_error = (float(np.abs(plan_segments - expected_rows).max())
                          if plan_segments.size else 0.0)
    plan_floor_error = abs(plan_floor - float(expected_plan_floor))
    plan_ok = (plan_ok and max(plan_anchor_error, plan_support_error, plan_floor_error)
               <= tolerance and plan_shift_error <= SHIFT_LIMIT
               and plan_segment_error <= tolerance)

    plan_strength = contact_strength(
        [dict(start=s["start"], end=s["end"], foot=s["foot"]) for s in expected_segments],
        frames, FPS, preset)
    expected_offsets, expected_transition = contact_offsets(
        probes, expected_plan_active, expected_plan_anchors, expected_plan_support,
        expected_plan_shift, expected_segments, FPS, plan_strength, expected_flight)
    expected_follow = free_follow_weights(expected_plan_active, expected_transition)
    expected_slip = material_slip(probes, after, expected_plan_active, expected_weights, FPS)
    expected_slip_values = np.asarray([
        expected_slip["support_material_speed_before_max_mps"],
        expected_slip["support_material_speed_before_p95_mps"],
        expected_slip["support_material_speed_after_max_mps"],
        expected_slip["support_material_speed_after_p95_mps"]], np.float64)
    offset_error = (float(np.abs(plan_offsets - expected_offsets).max()) if frames else 0.0)
    transition_ok = np.array_equal(plan_transition, expected_transition)
    follow_error = (float(np.abs(plan_follow - expected_follow).max()) if frames else 0.0)
    slip_error = float(np.nanmax(np.abs(plan_slip - expected_slip_values))) \
        if not np.all(np.isnan(expected_slip_values)) else 0.0
    plan_ok = (plan_ok and offset_error <= tolerance and follow_error <= tolerance
               and transition_ok and slip_error <= tolerance)
    ok = flight_ok and runs_ok and stance_ok and errors_ok and plan_ok
    print(f"  {name}: flight={int(flight.sum())}/{int(expected_flight.sum())} frames, "
          f"runs={len(runs)}/{len(expected_runs)}, stance {int(active.sum())}/"
          f"{int(expected_active.sum())} cells, strength max|diff|={error:.3e}, "
          f"weights={weight_error:.3e} points={point_error:.3e} "
          f"anchors={anchor_error:.3e}")
    print(f"  {name}: plan segments={len(plan_segments)}/{len(expected_rows)}, "
          f"anchors={plan_anchor_error:.3e} support={plan_support_error:.3e} "
          f"shift={plan_shift_error:.3e} segments={plan_segment_error:.3e} "
          f"floor={plan_floor_error:.3e}")
    print(f"  {name}: offsets={offset_error:.3e} follow={follow_error:.3e} "
          f"transition={int(plan_transition.sum())}/{int(expected_transition.sum())} "
          f"slip={slip_error:.3e} -> {'OK' if ok else 'FAIL'}")
    return ok


def run_levels(name: str, probes: np.ndarray, probabilities=None,
               preset: str = "normal", tolerance: float = LIMIT) -> bool:
    """Multi-level mode: stances keep their own height and the root is not shifted."""
    frames = len(probes)
    if probabilities is None:
        probabilities = np.where(probes[:, :, 1].reshape(frames, 4) < 0.05, 0.9, 0.05)
    work = Path(tempfile.mkdtemp(prefix="levels_"))
    np.savez(work / "in.npz", probes=probes.reshape(frames, 12), fps=np.array([FPS]),
             probabilities=np.asarray(probabilities, np.float64).reshape(frames, 4),
             preset=np.array([preset]), mode=np.array(["multi_level"]))
    process = subprocess.run([str(EXE), "--contact-plan", "--input", str(work / "in.npz"),
                              "--out", str(work / "plan.npz")], capture_output=True, text=True)
    if process.returncode != 0:
        raise SystemExit(f"{name}: mixamo_probe failed: {process.stderr}")
    print("  " + process.stdout.strip())
    with np.load(work / "plan.npz") as archive:
        active = archive["active"].astype(bool)
        anchors = archive["anchors"]
        support = archive["support"]
        shift = archive["shift"]
        floor = float(archive["floor"][0])
        segments = archive["segments"].reshape(-1, 9)

    expected = prepare_contacts(probes, np.asarray(probabilities, np.float64).reshape(frames, 4),
                               FPS, preset=preset, mode="multi_level")
    expected_active, expected_anchors, expected_support, expected_shift, expected_floor,         expected_segments = expected
    rows = np.asarray([[s["foot"], s["start"], s["end"], *s["anchor"], *s["anchor_end"]]
                       for s in expected_segments], np.float64).reshape(-1, 9)
    anchor_error = float(np.abs(anchors - expected_anchors).max()) if frames else 0.0
    support_error = float(np.abs(support - expected_support).max()) if frames else 0.0
    segment_error = (float(np.abs(segments - rows).max())
                     if segments.size and segments.shape == rows.shape else 0.0)
    ok = (np.array_equal(active, expected_active) and segments.shape == rows.shape
          and max(anchor_error, support_error, segment_error) <= tolerance
          and abs(floor - float(expected_floor)) <= tolerance
          and np.array_equal(shift, np.asarray(expected_shift, np.float64)))
    print(f"  {name}: levels contacts {int(active.sum())}/{int(expected_active.sum())} cells, "
          f"segments={len(segments)}/{len(rows)}, anchors={anchor_error:.3e} "
          f"support={support_error:.3e} floor={abs(floor - expected_floor):.3e} -> "
          f"{'OK' if ok else 'FAIL'}")
    return ok


def staircase(rng, frames=120) -> np.ndarray:
    """Three steps up: each stance keeps its own height."""
    heights = np.zeros(frames)
    heights[40:] = 0.12
    heights[80:] = 0.24
    return probes_from(heights, rng)


def traveling_foot(rng, frames=120) -> np.ndarray:
    """One planted foot slides a third of a metre, so its anchor must re-pin."""
    probes = probes_from(np.zeros(frames), rng)
    probes[:, [0, 1], 0] += np.linspace(0.0, 0.36, frames)[:, None]
    return probes


def main() -> int:
    rng = np.random.default_rng(71)
    ok = []
    ok.append(run("jump arc", jump_arc(rng), [[10, 40, 0], [45, 60, 1], [95, 140, 0]]))
    ok.append(run("flat stance", flat_stance(rng), [[0, 60, 0], [30, 120, 1]]))
    ok.append(run("slow drift", slow_drift(rng), [[0, 300, 0]]))
    ok.append(run("short clip", short_clip(rng), [[0, 3, 0]]))
    ok.append(run("heel toe roll", heel_toe_roll(rng), [[0, 120, 0], [0, 120, 1]]))
    ok.append(run("traveling foot", traveling_foot(rng), [[0, 120, 0], [0, 120, 1]]))
    ok.append(run_levels("levels flat", flat_stance(rng), preset="normal"))
    steps = staircase(rng)
    # Elevated stances are still confident: compare against the frame's lowest sole.
    lowest = steps[:, :, 1].reshape(len(steps), 4).min(axis=1, keepdims=True)
    confident = np.where(np.abs(steps[:, :, 1].reshape(len(steps), 4) - lowest) < 0.02,
                         0.9, 0.05)
    ok.append(run_levels("levels staircase", steps, confident, preset="strong"))
    ok.append(run("weak preset segments", flat_stance(rng), [[5, 25, 1]], preset="weak"))
    # A brief confidence dropout between two stances is bridged by the strong
    # preset; the normal preset keeps it open.
    walking = flat_stance(rng, 90)
    probabilities = np.where(walking[:, :, 1].reshape(90, 4) < 0.05, 0.9, 0.05)
    probabilities[40:42, :2] = 0.1
    ok.append(run("strong bridges a dropout", walking, [[10, 80, 0]], probabilities,
                  preset="strong"))
    ok.append(run("normal keeps the dropout", walking, [[10, 80, 0]], probabilities,
                  preset="normal"))
    ok.append(run("stance under a jump", jump_arc(rng), [[10, 40, 0]],
                  np.full((150, 4), 0.9), preset="normal"))
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
