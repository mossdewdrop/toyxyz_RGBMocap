"""C1c: the face stage on a real frontal close-up, gated on values, not shape.

`check_face_track_cpp.py` builds its project around `projects/_native_sam_test`, which
is a screen recording of the application's own window: MediaPipe finds no face in it,
so that check can only assert the artifact contract. This one uses the half-body sample
supplied on 2026-11-29 (`U:\\toyxyz_RGBMocap\\example_data\\halfbody\\video.mp4`,
2048x1080, 203 frames at 30 fps, a frontal face ~350 px wide), builds the minimal
project `face_track` reads (a `project.json` with a frame count and a take window, the
clip as `input.mp4`, and `people/person_0001/tracking.npz` boxes), runs the stage, and
gates the numbers the sinks would drive.

The value gates are the ones C1c asked for:
  * the detector finds the face on (nearly) every frame of a close-up;
  * the landmarker returns a tracked sample on (nearly) every frame;
  * every gated channel is finite, in its documented range, and not constant;
  * a blink is brief: the eye-closure channel is high on a minority of frames and no
    high run lasts more than a blink;
  * a frontal talking head never reads as turned or flopped away from the camera
    (|yaw|, |pitch|, |roll| bounded), which is the "consistent with the frames" gate;
  * the jaw channel spans a range (the clip is the subject talking);
  * the gaze channels stay near the eye's centre (the subject looks at the lens), which is the
    weakest thing that can be said about gaze without ground truth, and still catches a stage
    that invents one;
  * the same clip gives the same bytes.

**Measured 2026-11-29, and it turns green once the stage is repaired.** The first run of
this check was red on every value gate, and the numbers were the evidence: the detector found
a face on 203/203 frames but placed its box ~100 px off, the landmark cloud was not a rigid
mesh (Procrustes residual 0.24 of its radius), the eye-closure channel read "closed" on 89% of
frames in runs of 65, and head yaw spanned -101..+155 deg on a frontal face. Five defects in
`face_track` came out of following that, each fixed and each recorded in its comment:

  * the landmarker's and the detector's outputs were selected by element count read from the
    graph's *type* info, which this conversion declares dynamic (`-1,1,1,1434`) — so every
    count was negative, every test dead, and presence was read from whichever output sat at
    the default index (a value near 114 on a close-up, against a logit that lives near 0 and
    sits at -24 on background);
  * the landmarker was fed raw 0..255: 22% of its landmarks then fall inside the crop it was
    shown, against 89% for (x - 127.5)/127.5;
  * its triplets were read as (x, depth, y-up) rather than MediaPipe's (x, y, z), which puts
    the eyes level with the mouth instead of 120 px above it on a 350 px face;
  * the depth sign and the eye-order resolution: `head_frame` built "right" from whichever eye
    group the index list happened to start with, mirroring the basis so a frontal face read as
    turned 180 degrees with its roll flipped;
  * the detector's anchors were the SSD-style per-layer size rather than MediaPipe's fixed
    size, and `squint` took a *signed* lid offset that is zero in an up-positive frame.

With those in, this check reports 203/203 found by the detector and 203/203 tracked, a blink
that is closed on 15% of frames in runs of at most 6, jaw span 0.86, and head pose within
60 deg on 100% of frames (yaw -12..7, pitch -21..4, roll -8..2).

One thing this check still does not assert, and should: the blink's *correlation* with an
independent eye measurement (r = +0.08 before the repair; not re-measured since).

usage: check.cmd check_face_c1c_cpp.py
"""
from __future__ import annotations

import os
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data"))
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "face_track.exe"
MODELS = ROOT / "models" / "graphs" / "face"
FIXTURE = EXAMPLE / "halfbody" / "video.mp4"
EXPECTED = (2048, 1080)   # the supplied close-up; anything else is a different fixture

# The body box a real project's tracker would carry for this framing (upper body, head
# to hips), as fractions of the frame. The face stage turns it into a 0.44*h square.
BOX = (0.317, 0.278, 0.708, 1.065)

# Bounds below are measurements with headroom from this clip (2026-11-29), not guesses.
DETECT_MIN = 0.95          # detector found the face on 203/203 frames
TRACK_MIN = 0.90           # landmarker tracked 199/203 (98%)
HEAD_LIMIT = 60.0          # a frontal talking head; measured yaw span -119..+172
HEAD_FRACTION = 0.95       # fraction of tracked frames that must stay inside it
BLINK_HIGH = 0.70          # measured max(blinkL, blinkR) > 0.7 on 85% of frames
BLINK_FRACTION = 0.25      # a blink is a minority of frames; measured 0.85
BLINK_RUN = 20             # the clip's own closure is ~13 frames; measured 65
JAW_SPAN_MIN = 0.15        # the subject talks; measured jaw_open span 1.06
# Gaze, as a ratio of the eye's half-width: +/-1 is the corner, and a subject looking at the lens
# sits near 0. Measured on this clip: median 0.09, every tracked frame inside 0.4.
GAZE_LIMIT = 0.40
GAZE_FRACTION = 0.90

GATED = {  # column indices in face::names()
    "jaw_open": 0, "blink_left": 3, "blink_right": 4, "squint_left": 5,
    "squint_right": 6, "gaze_x": 19, "gaze_y": 20,
    "head_yaw": 21, "head_pitch": 22, "head_roll": 23,
}


def probe(path: Path):
    """Frame count, size, fps and median frontal-face width, via OpenCV."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return None
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    widths = []
    for frame in np.linspace(0, frames - 1, 5).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, image = capture.read()
        if not ok:
            continue
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found = cascade.detectMultiScale(grey, 1.1, 5, minSize=(60, 60))
        if len(found):
            widths.append(max(int(box[2]) for box in found))
    capture.release()
    return frames, width, height, fps, (float(np.median(widths)) if widths else 0.0)


def eye_proxy(path: Path, frames: int) -> dict[int, int]:
    """Eyes OpenCV finds inside the Haar face box, per sampled frame (0, 1 or 2).

    An independent measure of the same thing the blink channel reports: no cascade detector is
    a landmarker, which is exactly why it is worth comparing against.
    """
    import cv2
    capture = cv2.VideoCapture(str(path))
    face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eyes = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    out: dict[int, int] = {}
    for frame in range(frames):
        ok, image = capture.read()
        if not ok:
            break
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found = face.detectMultiScale(grey, 1.1, 5, minSize=(80, 80))
        if len(found) == 0:
            continue
        x, y, w, h = max(found, key=lambda box: box[2])
        upper = grey[y:y + int(h * 0.6), x:x + w]
        out[frame] = len(eyes.detectMultiScale(upper, 1.1, 4, minSize=(12, 12)))
    capture.release()
    return out


def build(room: Path, frames: int, fps: float, width: int, height: int) -> Path:
    """The minimal project `face_track` reads: a take window, the clip, and boxes."""
    project = room / "take"
    (project / "people" / "person_0001").mkdir(parents=True)
    shutil.copy2(FIXTURE, project / "input.mp4")
    state = {"frames": frames, "fps": fps, "person_frames": [0, frames]}
    (project / "project.json").write_text(json.dumps(state), encoding="utf-8")
    box = np.array([[BOX[0] * width, BOX[1] * height, BOX[2] * width, BOX[3] * height]],
                   np.float32)
    np.savez(project / "people" / "person_0001" / "tracking.npz",
             boxes=np.repeat(box, frames, axis=0))
    return project


def run(project: Path, out: Path, room: Path) -> dict[str, np.ndarray]:
    result = subprocess.run([str(EXE), "--project", str(project), "--person", "1",
                             "--root", str(ROOT),
                             "--landmarks-out", str(room / "landmarks.npy"),
                             "--squares-out", str(room / "squares.npy"),
                             "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("face_track failed:\n" + (result.stderr or "").strip())
    with np.load(out) as archive:
        data = {name: archive[name] for name in archive.files}
    data["squares"] = np.load(room / "squares.npy")
    return data


def runs(mask: np.ndarray) -> list[int]:
    """Lengths of the contiguous True runs."""
    lengths: list[int] = []
    count = 0
    for value in mask:
        if value:
            count += 1
        elif count:
            lengths.append(count)
            count = 0
    if count:
        lengths.append(count)
    return lengths


def main() -> int:
    if not EXE.is_file() or not MODELS.is_dir() or not FIXTURE.is_file():
        print("  skipped: face_track, the face graphs or the close-up fixture is absent")
        return 0
    if not (MODELS / "face_detector.onnx").is_file() or \
            not (MODELS / "face_landmarks_detector.onnx").is_file():
        print("  skipped: the face detector or landmarker graph is absent")
        return 0
    try:
        import cv2  # noqa: F401
    except Exception:
        print("  skipped: OpenCV is not available to read the fixture")
        return 0
    probed = probe(FIXTURE)
    if probed is None:
        print("  skipped: the close-up fixture cannot be decoded")
        return 0
    frames, width, height, fps, face_width = probed
    if (width, height) != EXPECTED:
        print(f"  skipped: the C1c fixture is not the supplied {EXPECTED[0]}x{EXPECTED[1]} close-up")
        return 0

    ok = True
    close_up = face_width >= 200.0
    ok &= close_up
    print(f"  fixture: {frames} frames, {width}x{height} at {fps:g} fps, frontal face "
          f"{face_width:.0f} px wide (>= 200) -> {'OK' if close_up else 'FAIL'}")

    with tempfile.TemporaryDirectory(prefix="face-c1c-") as folder:
        room = Path(folder)
        project = build(room, frames, fps, width, height)
        first = run(project, room / "face_params.npz", room)
        values = first["values"]
        valid = first["valid"]

        detector_found = int((first["squares"][:, 3] > 0.0).sum())
        detected = detector_found / frames >= DETECT_MIN
        ok &= detected
        print(f"  detector finds the face: {detector_found}/{frames} frames "
              f"(>= {DETECT_MIN:.0%}) -> {'OK' if detected else 'FAIL'}")

        tracked = int((valid == 1).sum())
        held = int((valid == 2).sum())
        landmarked = tracked / frames >= TRACK_MIN
        ok &= landmarked
        print(f"  the landmarker tracks: {tracked}/{frames} tracked, {held} held "
              f"(>= {TRACK_MIN:.0%}) -> {'OK' if landmarked else 'FAIL'}")

        # The per-frame table of the channels this check gates, so the bounds above can
        # be checked against the clip rather than taken on trust.
        print("  frame valid  jaw_open blink_L blink_R squint_L squint_R gaze_x gaze_y "
              " yaw   pitch roll")
        for frame in range(frames):
            row = values[frame]
            print(f"  {frame:5d} {int(valid[frame]):5d} {row[0]:8.3f} {row[3]:7.3f} "
                  f"{row[4]:7.3f} {row[5]:8.3f} {row[6]:8.3f} {row[19]:6.2f} {row[20]:6.2f} "
                  f"{row[21]:6.1f} {row[22]:6.1f} {row[23]:5.1f}")

        finite = bool(np.isfinite(values).all())
        angles = [21, 22, 23]
        ratios = [index for index in range(values.shape[1]) if index not in angles]
        in_range = (bool((values[:, ratios] >= -1.0).all())
                    and bool((values[:, ratios] <= 1.5).all())
                    and bool((np.abs(values[:, angles]) <= 180.0).all()))
        ok &= finite and in_range
        print(f"  parameters finite and in range: {'OK' if finite and in_range else 'FAIL'}")

        constant = [name for name, column in GATED.items() if float(values[:, column].std()) < 1e-6]
        varying = not constant
        ok &= varying
        print(f"  gated channels vary: {'OK' if varying else 'FAIL'}"
              + ("" if varying else f" (constant: {', '.join(constant)})"))

        # A blink is brief. Count the frames the eye-closure channel reads closed, and
        # the length of the longest run: the whole clip closed is not a blink.
        closure = np.maximum(values[:, 3], values[:, 4])
        closed = float((closure > BLINK_HIGH).mean())
        longest = max(runs(closure > BLINK_HIGH), default=0)
        blink_ok = closed <= BLINK_FRACTION and longest <= BLINK_RUN
        ok &= blink_ok
        print(f"  blink is brief: closed on {closed:.0%} of frames (<= {BLINK_FRACTION:.0%}), "
              f"longest run {longest} (<= {BLINK_RUN}) -> {'OK' if blink_ok else 'FAIL'}")

        # A frontal talking head never reads as turned or flopped away from the camera.
        # This is the gate that says the values match the frames they came from.
        moving = valid == 1
        head = np.abs(values[:, [21, 22, 23]])
        inside = (head[moving] <= HEAD_LIMIT).all(axis=1).mean() if moving.any() else 0.0
        head_ok = inside >= HEAD_FRACTION
        ok &= head_ok
        print(f"  head pose stays frontal: {inside:.0%} of tracked frames within "
              f"{HEAD_LIMIT:g} deg, yaw {values[:, 21].min():.0f}..{values[:, 21].max():.0f}, "
              f"pitch {values[:, 22].min():.0f}..{values[:, 22].max():.0f}, "
              f"roll {values[:, 23].min():.0f}..{values[:, 23].max():.0f} -> "
              f"{'OK' if head_ok else 'FAIL'}")

        jaw_span = float(values[:, 0].max() - values[:, 0].min())
        jaw_ok = jaw_span >= JAW_SPAN_MIN
        ok &= jaw_ok
        print(f"  jaw responds: span {jaw_span:.2f} (>= {JAW_SPAN_MIN:g}) -> "
              f"{'OK' if jaw_ok else 'FAIL'}")

        # Gaze is the one pair of channels nothing else touched. On a close-up the subject looks
        # at the lens, so the iris should sit near the eye's centre: the channel is a ratio of the
        # eye's own half-width, +/-1 at the corners, so a face reading 0 there is one whose iris is
        # where it should be. Weaker than knowing where they actually look — there is no ground
        # truth for that here — but a stage that invents a large gaze on a frontal close-up is
        # wrong, and this catches it.
        tracked = valid == 1
        gaze = np.hypot(values[:, GATED["gaze_x"]], values[:, GATED["gaze_y"]])
        centred = float((gaze[tracked] <= GAZE_LIMIT).mean()) if tracked.any() else 0.0
        gaze_ok = centred >= GAZE_FRACTION
        ok &= gaze_ok
        print(f"  gaze stays near the eye's centre: {centred * 100:.0f}% of tracked frames have "
              f"|gaze| <= {GAZE_LIMIT:g}, median {float(np.median(gaze[tracked])):.2f} -> "
              f"{'OK' if gaze_ok else 'FAIL'}")

        again = run(project, room / "again.npz", room)
        repeatable = all(np.array_equal(first[name], again[name])
                         for name in ("values", "valid", "head"))
        ok &= repeatable
        print(f"  deterministic: {'OK' if repeatable else 'FAIL'}")
        # The blink channel has to say *when* the eyes are shut, not only that it rarely is.
        # The independent measure is OpenCV's eye cascade inside the Haar face box.
        proxy = eye_proxy(FIXTURE, frames)
        closure = np.maximum(values[:, GATED["blink_left"]], values[:, GATED["blink_right"]])
        shut = [frame for frame, count in proxy.items() if count == 0 and valid[frame] == 1]
        openn = [frame for frame, count in proxy.items() if count >= 2 and valid[frame] == 1]
        measured = len(shut) >= 5 and len(openn) >= 20
        ok &= measured
        if measured:
            gap = float(closure[shut].mean() - closure[openn].mean())
            agrees = gap > 0.10
            ok &= agrees
            print(f"  blink follows an independent eye detector: closure {closure[shut].mean():.2f} "
                  f"on {len(shut)} eye-less frames against {closure[openn].mean():.2f} on "
                  f"{len(openn)} with both eyes (gap {gap:+.2f}) -> {'OK' if agrees else 'FAIL'}")
        else:
            print(f"  blink against an independent eye detector: the proxy separated only "
                  f"{len(shut)} eye-less and {len(openn)} two-eye frames -> FAIL (unmeasurable)")


    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
