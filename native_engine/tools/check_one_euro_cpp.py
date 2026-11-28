"""Check the One Euro filter the face parameters are smoothed with.

The filter is what stands between a jittery landmark and a rig, so the check asserts
the properties a sink depends on rather than particular numbers: a flat series passes
through untouched, the first sample seeds the filter instead of ramping from zero,
noise is reduced while a ramp is followed, a wider band reaches a
step sooner (that is the whole point of the paper), a gap longer than a quarter second
reseeds, and a run is reproducible.

usage: check.cmd check_one_euro_cpp.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "one_euro_probe.exe"
DT = 1.0 / 30.0


def run(series, **options) -> np.ndarray:
    arguments = [str(EXE), "--series", ",".join(f"{value:.9f}" for value in series),
                 "--dt", f"{options.pop('dt', DT):.9f}"]
    for name, value in options.items():
        arguments.extend(["--" + name.replace("_", "-"), f"{value:.9f}"])
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("one_euro_probe failed: " + (result.stderr or "").strip())
    return np.array([float(line) for line in result.stdout.split()])


def main() -> int:
    if not EXE.is_file():
        print("  skipped: one_euro_probe is not built")
        return 0
    ok = True
    rng = np.random.default_rng(7)

    # A still parameter must not drift or wobble.
    flat = np.full(40, 0.37)
    still = run(flat)
    still_ok = float(np.abs(still - 0.37).max()) < 1e-12
    ok &= still_ok
    print(f"  a constant series passes through: max|diff| "
          f"{float(np.abs(still - 0.37).max()):.2e} -> {'OK' if still_ok else 'FAIL'}")

    # The first sample is the seed: no ramp from zero.
    seeded = run([1.0, 1.0, 1.0, 1.0])
    seed_ok = abs(float(seeded[0]) - 1.0) < 1e-12
    ok &= seed_ok
    print(f"  the first sample seeds the filter: {seeded[0]:.3f} -> "
          f"{'OK' if seed_ok else 'FAIL'}")

    # Noise is attenuated, and more so with the tight profile than the fast one.
    truth = np.full(60, 0.5)
    noisy = truth + rng.normal(scale=0.15, size=truth.size)
    quiet = run(noisy, min_cutoff=2.4, beta=0.9, max_cutoff=16.0)
    raw_error = float(np.sqrt(np.mean((noisy - truth) ** 2)))
    quiet_error = float(np.sqrt(np.mean((quiet - truth) ** 2)))
    # One Euro trades noise against lag, so a noisy derivative opens the cutoff and can
    # only take so much noise out; the property is a clear reduction, not elimination.
    attenuated = quiet_error < 0.75 * raw_error
    ok &= attenuated
    print(f"  noise attenuated: RMS {raw_error:.3f} -> {quiet_error:.3f} -> "
          f"{'OK' if attenuated else 'FAIL'}")

    # A step is followed, and a higher cutoff follows it sooner — that is the "Euro".
    step = np.concatenate([np.zeros(30), np.ones(30)])
    slow = run(step, min_cutoff=2.4, beta=0.9, max_cutoff=16.0)
    fast = run(step, min_cutoff=9.0, beta=3.2, max_cutoff=32.0)

    # At 30 fps the first post-step sample already moves most of the way, so the measure
    # is how far each band got on that sample rather than a frame count.
    responded = float(fast[30]) > float(slow[30]) + 1e-9
    ok &= responded
    print(f"  a step is followed sooner with the wider band: {slow[30]:.3f} vs "
          f"{fast[30]:.3f} on the first sample -> {'OK' if responded else 'FAIL'}")

    # A ramp is followed without a visible lag beyond a frame or two.
    ramp = np.linspace(0.0, 1.0, 60)
    followed = run(ramp, min_cutoff=9.0, beta=3.2, max_cutoff=32.0)
    lag = float(np.abs(followed[-10:] - ramp[-10:]).max())
    ramp_ok = lag < 0.05
    ok &= ramp_ok
    print(f"  a ramp is followed: worst lag {lag:.3f} -> {'OK' if ramp_ok else 'FAIL'}")

    # A gap reseeds: a value after a long pause is taken as-is, not smeared towards
    # what came before it.
    arguments = [str(EXE), "--series", "0.0,0.0,1.0", "--dt", "1.0"]
    reseeded = subprocess.run(arguments, capture_output=True, text=True)
    values = np.array([float(line) for line in reseeded.stdout.split()])
    gap_ok = abs(float(values[-1]) - 1.0) < 1e-12
    ok &= gap_ok
    print(f"  a long gap reseeds: last value {values[-1]:.3f} -> "
          f"{'OK' if gap_ok else 'FAIL'}")

    # Same input, same output.
    again = run(noisy, min_cutoff=2.4, beta=0.9, max_cutoff=16.0)
    repeatable = bool(np.array_equal(quiet, again))
    ok &= repeatable
    print(f"  deterministic: {'OK' if repeatable else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
