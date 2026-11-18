"""Diff the C++ source-animation stage against `mocap/source_animation.fit`.

Both sides get the same rig, root path, inferred rotation frames and goal joint
positions. Compared: local rotations, world rotations and joint positions.

usage: runtime/python.exe native_engine/tools/check_source_animation_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mocap import mixamo_rig  # noqa: E402
from mocap.source_animation import source_rig  # noqa: E402
from check_mixamo_retarget_cpp import root_sequence, world_sequence  # noqa: E402
from check_mixamo_skeleton_cpp import anatomy_joints, human_rest  # noqa: E402

EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
LIMIT = 1e-9
FPS = 30.0


def build_rig(rest: np.ndarray) -> dict:
    anatomy = anatomy_joints(np.random.default_rng(3), rest, 55)
    return source_rig(mixamo_rig.skeleton(rest, anatomy, source_anchors=True), rest)


def neutral_points(rig: dict, roots: np.ndarray, world: np.ndarray):
    """Joint positions before any roll stabilisation; they are the goal set."""
    frames = len(roots)
    carried = np.tile(np.eye(3), (frames, 52, 1, 1))
    carried[:, :22] = world @ rig["alignment"]
    for joint in range(22, 52):
        carried[:, joint] = carried[:, rig["parents"][joint]]
    local = carried.copy()
    for joint, parent in enumerate(rig["parents"]):
        if parent >= 0:
            local[:, joint] = carried[:, parent].swapaxes(-1, -2) @ carried[:, joint]
    points, _ = mixamo_rig.fk(rig, roots, local)
    return points[:, :22]


def run(name: str, rig: dict, roots: np.ndarray, world: np.ndarray, goals: np.ndarray,
        tolerance: float = LIMIT, expect_reject: bool = False,
        endpoints: np.ndarray | None = None) -> bool:
    frames = len(roots)
    work = Path(tempfile.mkdtemp(prefix="source_animation_"))
    payload = dict(rest=np.asarray(rig["rest"], np.float64),
                   parents=np.asarray(rig["parents"], np.int64),
                   alignment=np.asarray(rig["alignment"], np.float64).reshape(22, 9),
                   ends=np.asarray(rig["ends"], np.float64),
                   root=roots, source_world=np.asarray(world, np.float64).reshape(frames, 22, 9),
                   goals=np.asarray(goals, np.float64).reshape(frames, 22, 3),
                   fps=np.array([FPS]))
    if endpoints is not None:
        payload["surface_endpoints"] = np.asarray(endpoints, np.float64).reshape(frames, 8, 4, 3)
    np.savez(work / "in.npz", **payload)
    result = subprocess.run([str(EXE), "--animate", "--input", str(work / "in.npz"),
                             "--out", str(work / "out.npz")], capture_output=True, text=True)
    rejected = result.returncode != 0
    if expect_reject:
        ok = rejected
        print(f"  {name}: " + (f"rejected ({result.stderr.strip()})" if rejected
                               else "accepted, expected a rejection") +
              f" -> {'OK' if ok else 'FAIL'}")
        return ok
    if rejected:
        raise SystemExit(f"{name}: mixamo_probe failed: {result.stderr}")
    print("  " + result.stdout.strip())
    with np.load(work / "out.npz") as archive:
        got = {key: archive[key] for key in archive.files}
    local, points, absolute = source_rig_fit(rig, roots, world, goals, endpoints)
    errors = {
        "local": float(np.abs(got["local"].reshape(frames, 52, 3, 3) - local).max()),
        "world": float(np.abs(got["absolute"].reshape(frames, 52, 3, 3) - absolute).max()),
        "points": float(np.abs(got["points"].reshape(frames, 52, 3) - points).max()),
    }
    worst = max(errors.values())
    print(f"  {name}: " + " ".join(f"{key}={value:.3e}" for key, value in errors.items()) +
          f" -> {'OK' if worst <= tolerance else 'FAIL'}")
    return worst <= tolerance


def source_rig_fit(rig: dict, roots: np.ndarray, world: np.ndarray, goals: np.ndarray,
                   endpoints=None):
    from mocap.source_animation import fit

    return fit(rig, roots, world, goals, fps=FPS, surface_endpoints=endpoints)


def main() -> int:
    rng = np.random.default_rng(41)
    rest = human_rest(rng)
    rig = build_rig(rest)
    frames = 12
    world = world_sequence(rng, frames, smooth=True)
    roots = root_sequence(rng, frames)
    goals = neutral_points(rig, roots, world)
    ok = [run("smooth motion", rig, roots, world, goals)]

    jumpy = world_sequence(rng, frames, smooth=False)
    ok.append(run("jumpy motion", rig, roots, jumpy, neutral_points(rig, roots, jumpy)))

    # Surface endpoints drive the paired roll pass.
    samples = rng.normal(scale=0.05, size=(frames, 8, 4, 3))
    ok.append(run("surface roll", rig, roots, world, goals, endpoints=samples))
    clean = rng.normal(scale=0.05, size=(frames, 8, 4, 3))
    ok.append(run("surface roll, jumpy", rig, roots, jumpy,
                  neutral_points(rig, roots, jumpy), endpoints=clean))
    poisoned = samples.copy()
    poisoned[0, 0, 0, 1] = np.nan
    ok.append(run("non-finite surface", rig, roots, world, goals, endpoints=poisoned,
                  expect_reject=True))

    # The fixed-length rig cannot hold a goal set the source pose does not describe.
    broken = goals.copy()
    broken[:, 7] += 0.01
    ok.append(run("goals outside the rig", rig, roots, world, broken, expect_reject=True))

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
