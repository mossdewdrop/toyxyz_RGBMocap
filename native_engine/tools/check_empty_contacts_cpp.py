"""An empty contact set means "lock nothing", not "use the automatic stances".

Upstream 4a2e22f makes an empty foot-contact set degrade to no foot lock. In this engine
the plan is built from the detector until the user saves timing, and a saved edit with
zero intervals is a legitimate state: it says the actor never has a stance, so the solver
must invent no pins and no ground shift from it. The failure this guards against is the
quiet one — an empty set being read as "no timing" and the automatic stances leaking back
in, which looks like the user's edit was ignored.

`mixamo_probe --contact-plan` runs `correction::prepare` directly, so the contact plan can
be asserted without a model or a clip. One synthetic stride:

  * no timing at all           -> the automatic stances, segments > 0;
  * timing saved with no runs  -> segments == 0, no locked frame, the floor still resolved;
  * a real timing              -> exactly the intervals that were asked for.

usage: check.cmd check_empty_contacts_cpp.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "mixamo_probe.exe"
FRAMES = 24
FPS = 30.0


def stride() -> tuple[np.ndarray, np.ndarray]:
    """Half a second on the left foot, half a second on the right."""
    probes = np.zeros((FRAMES, 4, 3), dtype=np.float64)
    probabilities = np.full((FRAMES, 4), 0.04, dtype=np.float64)
    half = FRAMES // 2
    for frame in range(FRAMES):
        stance = 0 if frame < half else 1
        for foot in (0, 1):
            planted = foot == stance
            for probe in (0, 1):
                slot = foot * 2 + probe
                probes[frame, slot] = (-0.09 + 0.18 * foot, 0.0 if planted else 0.12,
                                       -0.04 + 0.08 * probe)
                probabilities[frame, slot] = 0.95 if planted else 0.04
    return probes, probabilities


def run(room: Path, tag: str, counts, ranges) -> tuple[dict, np.ndarray]:
    payload = {"probes": stride()[0].reshape(-1),
               "probabilities": stride()[1].reshape(-1),
               "fps": np.array([FPS])}
    if counts is not None:
        payload["counts"] = np.asarray(counts, dtype=np.float64)
        payload["ranges"] = np.asarray(ranges, dtype=np.float64)
    source = room / f"{tag}-in.npz"
    out = room / f"{tag}-out.npz"
    np.savez(source, **payload)
    result = subprocess.run([str(EXE), "--contact-plan", "--input", str(source),
                             "--out", str(out)], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"contact plan failed ({tag}):\n" + (result.stderr or "").strip())
    numbers = {key: float(value) for key, value in
               re.findall(r"(frames|floor|segments|contacts)=(-?[\d.]+)", result.stdout)}
    with np.load(out) as archive:
        active = np.array(archive["active"])
    return numbers, active


def main() -> int:
    if not EXE.is_file():
        print("  skipped: mixamo_probe is not built")
        return 0
    ok = True
    with tempfile.TemporaryDirectory(prefix="empty-contacts-") as folder:
        room = Path(folder)

        automatic, automatic_active = run(room, "automatic", None, None)
        locked = int(automatic_active.sum())
        has_automatic = automatic["segments"] > 0 and locked > 0
        ok &= has_automatic
        print(f"  no timing: {int(automatic['segments'])} segments, {locked} locked frames "
              f"-> {'OK' if has_automatic else 'FAIL'}")

        empty, empty_active = run(room, "empty", [0, 0], [])
        no_locks = (empty["segments"] == 0 and int(empty_active.sum()) == 0
                    and np.isfinite(empty["floor"]))
        ok &= no_locks
        print(f"  empty timing: {int(empty['segments'])} segments, "
              f"{int(empty_active.sum())} locked frames, floor {empty['floor']:.4f} m -> "
              f"{'OK' if no_locks else 'FAIL'}")

        # The empty edit has to be *different* from the automatic plan, or it was ignored.
        ignored = np.array_equal(empty_active, automatic_active)
        ok &= not ignored
        print(f"  the empty edit is not silently dropped -> "
              f"{'OK' if not ignored else 'FAIL'}")

        timing, timing_active = run(room, "timing", [1, 1], [0, 9, 9, 20])
        exact = (timing["segments"] == 2
                 and int(timing_active[:9, 0].sum()) == 9
                 and int(timing_active[9:20, 1].sum()) == 11
                 and int(timing_active.sum()) == 20)
        ok &= exact
        print(f"  saved timing: {int(timing['segments'])} segments, "
              f"{int(timing_active.sum())} locked frames -> {'OK' if exact else 'FAIL'}")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
