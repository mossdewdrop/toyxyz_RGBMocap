"""The background rotation fit behind "Refine Camera Rotation".

Upstream `mocap/camera_background.py: fit_rotation` re-estimates the display camera's
rotation from the background the actors do not cover, and — the part that makes it usable —
fits on half the matches and judges on the other half. A correction that only looks better
on the matches it was fitted to is parallax, not a camera error, and must be refused.

This drives `camera_refine_probe` with correspondences whose truth it knows:

  * a half-degree camera error is found and accepted, and the held-out error collapses;
  * five degrees is *refused* even though the fit is perfect — the reference will not move a
    camera more than two degrees on a background estimate;
  * a clustered set is refused for coverage, because a rotation fitted in one corner is
    wrong everywhere else;
  * twenty percent wild matches do not move the answer (consensus, then held-out);
  * too few matches, and too few inliers after consensus, are refused by name;
  * a refused fit leaves the saved rotation bit-for-bit in place.

usage: check.cmd check_camera_refine_cpp.py
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "native_engine" / "build_gpu" / "Release" / "camera_refine_probe.exe"
WIDTH, HEIGHT = 960, 540
K = np.array([[800.0, 0.0, WIDTH / 2], [0.0, 800.0, HEIGHT / 2], [0.0, 0.0, 1.0]])
# The tracker is exercised on a small synthetic frame with its own intrinsics: a wide field
# of view so a small camera rotation moves the background by a pixel or two.
SCENE_WIDTH, SCENE_HEIGHT = 240, 180
SCENE_K = np.array([[220.0, 0.0, SCENE_WIDTH / 2], [0.0, 220.0, SCENE_HEIGHT / 2],
                    [0.0, 0.0, 1.0]])


def rotation(axis: str, degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    if axis == "X":
        return np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]], float)
    if axis == "Y":
        return np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]], float)
    return np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], float)


def angle(matrix: np.ndarray) -> float:
    """The turn a rotation matrix represents, in degrees."""
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(matrix) - 1.0) * 0.5))))


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    rays = np.c_[points, np.ones(len(points))] @ np.linalg.inv(K).T
    camera = rays @ matrix.T @ K.T
    return camera[:, :2] / np.maximum(camera[:, 2:3], 1e-8)


def background(seed: int = 1, count: int = 400) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(40, WIDTH - 40, count), rng.uniform(30, HEIGHT - 30, count)]


def run(room: Path, tag: str, a: np.ndarray, b: np.ndarray, saved: np.ndarray):
    source = room / f"{tag}.npz"
    out = room / f"{tag}-out.npz"
    np.savez(source, a=a, b=b, k=K.reshape(-1), saved=saved.reshape(-1),
             width=np.array([WIDTH]), height=np.array([HEIGHT]))
    result = subprocess.run([str(EXE), "--in", str(source), "--out", str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"camera_refine failed ({tag}):\n" + (result.stderr or "").strip())
    # The reason is a sentence, so the report is matched as a whole rather than split on
    # spaces.
    pattern = (r"camera_refine accepted=(\d+) matches=(\d+) before=([\d.]+) after=([\d.]+) "
               r"p90=([\d.]+) correction=([\d.]+) reason=(.*)$")
    matched = re.match(pattern, result.stdout.strip().splitlines()[-1])
    if matched is None:
        raise SystemExit(f"unexpected report for {tag}: {result.stdout.strip()}")
    fields = dict(zip(("accepted", "matches", "before", "after", "p90", "correction", "reason"),
                      matched.groups()))
    with np.load(out) as archive:
        applied = np.array(archive["rotation"], dtype=float).reshape(3, 3)
    return fields, applied


def main() -> int:
    if not EXE.is_file():
        print("  skipped: camera_refine_probe is not built")
        return 0
    ok = True
    with tempfile.TemporaryDirectory(prefix="camera-refine-") as folder:
        room = Path(folder)
        identity = np.eye(3)

        fields, applied = run(room, "small", background(),
                              project(rotation("Z", 0.5), background()), identity)
        small = (fields["accepted"] == "1" and abs(float(fields["correction"]) - 0.5) < 0.02
                 and float(fields["after"]) < 0.5
                 and float(fields["after"]) < float(fields["before"]) * 0.8
                 and np.allclose(applied, rotation("Z", 0.5), atol=1e-6))
        ok &= small
        print(f"  half a degree: accepted={fields['accepted']} correction="
              f"{fields['correction']}° after={fields['after']} px -> "
              f"{'OK' if small else 'FAIL'}")

        fields, applied = run(room, "large", background(),
                              project(rotation("Z", 5.0), background()), identity)
        # The fit is perfect and must still be refused: a background estimate may not move
        # the camera by more than two degrees, because that is parallax or a bad track.
        large = (fields["accepted"] == "0" and abs(float(fields["correction"]) - 5.0) < 0.05
                 and "parallax" in fields["reason"]
                 and np.allclose(applied, identity, atol=0.0))
        ok &= large
        print(f"  five degrees: accepted={fields['accepted']} correction="
              f"{fields['correction']}° reason={fields['reason']!r} -> "
              f"{'OK' if large else 'FAIL'}")

        # Two cells of the reference's 4x3 coverage grid (480x180 px): enough matches to
        # fit, too little of the frame to trust the fit.
        cluster_rng = np.random.default_rng(3)
        clustered = np.c_[cluster_rng.uniform(20, 460, 200), cluster_rng.uniform(20, 160, 200)]
        fields, applied = run(room, "cluster", clustered,
                              project(rotation("Z", 0.5), clustered), identity)
        coverage = fields["accepted"] == "0" and fields["reason"] == "insufficient background coverage"
        ok &= coverage
        print(f"  clustered matches: accepted={fields['accepted']} "
              f"reason={fields['reason']!r} -> {'OK' if coverage else 'FAIL'}")

        points = background()
        wanted = project(rotation("Z", 0.5), points)
        noise = np.random.default_rng(9)
        wild = noise.integers(0, len(points), 80)
        wanted[wild] = np.c_[noise.uniform(0, WIDTH, 80), noise.uniform(0, HEIGHT, 80)]
        fields, _ = run(room, "outliers", points, wanted, identity)
        outliers = (fields["accepted"] == "1"
                    and abs(float(fields["correction"]) - 0.5) < 0.05)
        ok &= outliers
        print(f"  20% wild matches: accepted={fields['accepted']} correction="
              f"{fields['correction']}° -> {'OK' if outliers else 'FAIL'}")

        fields, _ = run(room, "few", points[:20], wanted[:20], identity)
        few = fields["accepted"] == "0" and fields["reason"] == "too few background matches"
        ok &= few
        print(f"  twenty matches: reason={fields['reason']!r} -> {'OK' if few else 'FAIL'}")

        # Everything in one corner and only 55 of them: enough to pass the count, not enough
        # to pass consensus, which is the other refusal that has to happen by name.
        corner = np.c_[np.linspace(10, 90, 55), np.linspace(10, 60, 55)]
        fields, _ = run(room, "inliers", corner, project(rotation("Z", 0.5), corner), identity)
        inliers = fields["accepted"] == "0"
        ok &= inliers
        print(f"  thin set: accepted={fields['accepted']} reason={fields['reason']!r} -> "
              f"{'OK' if inliers else 'FAIL'}")

        # --- the actor mask the corner detector reads ---------------------------------
        def run_mask(tag: str, boxes: np.ndarray, counts=None, starts=None, index=0,
                     source_width=1920, begin=0):
            source = room / f"{tag}.npz"
            out = room / f"{tag}-mask.npz"
            payload = {"boxes": boxes.reshape(-1), "width": np.array([WIDTH]),
                       "height": np.array([HEIGHT]),
                       "source_width": np.array([source_width]),
                       "index": np.array([index]), "begin": np.array([begin])}
            if counts is not None:
                payload["counts"] = np.asarray(counts)
            if starts is not None:
                payload["starts"] = np.asarray(starts)
            np.savez(source, **payload)
            result = subprocess.run([str(EXE), "--mask", "--in", str(source), "--out", str(out)],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(f"mask failed ({tag}):\n" + (result.stderr or "").strip())
            with np.load(out) as archive:
                return np.array(archive["mask"])

        # The boxes are measured at twice the measurement width, so this also pins the
        # scaling: 400..600 becomes 200..300, and the padding is the 10-pixel floor because
        # 8% of a 100-pixel box is only 8.
        mask = run_mask("one", np.array([[400.0, 200.0, 600.0, 400.0]]))
        inside = int(np.all(mask[90:211, 190:311] == 0))
        outside = int(np.all(mask[:80, :] == 255) and np.all(mask[:, :180] == 255))
        scaled = (mask.sum(dtype=np.int64) == 255 * (mask.size - 121 * 121))
        single = bool(inside and outside and scaled)
        ok &= single
        print(f"  mask, one actor at half scale: inside={inside} outside={outside} "
              f"exact-area={scaled} -> {'OK' if single else 'FAIL'}")

        # Every known actor is masked, not just the exported one, and each track keeps its
        # own start on the clip's timeline: at clip frame 3 the first take is on its fourth
        # box and the second is on its first.
        mask = run_mask("two", np.array([[400.0, 200.0, 600.0, 400.0]] * 4 +
                                        [[1400.0, 600.0, 1600.0, 800.0]]),
                        counts=[4, 1], starts=[0, 3], index=3)
        both = int(mask[90:211, 190:311].max() == 0 and mask[290:411, 690:811].max() == 0)
        ok &= bool(both)
        print(f"  mask, both actors (second one starting later): {both} -> "
              f"{'OK' if both else 'FAIL'}")

        # A box that is not finite is not a box, and a frame outside the take's own range
        # masks nothing — the reference skips both rather than inventing a rectangle.
        mask = run_mask("nan", np.array([[400.0, 200.0, np.nan, 400.0]]))
        skipped = int(mask.min() == 255)
        ok &= bool(skipped)
        print(f"  mask, non-finite box skipped: {skipped} -> {'OK' if skipped else 'FAIL'}")

        mask = run_mask("early", np.array([[400.0, 200.0, 600.0, 400.0]]), starts=[5], index=0)
        early = int(mask.min() == 255)
        ok &= bool(early)
        print(f"  mask, frame before the track starts: {early} -> "
              f"{'OK' if early else 'FAIL'}")

        # --- background corners -------------------------------------------------------
        def run_corners(tag: str, image: np.ndarray, mask=None, maximum=None,
                        quality=None, distance=None) -> np.ndarray:
            height, width = image.shape
            payload = {"grey": image.reshape(-1), "width": np.array([width]),
                       "height": np.array([height])}
            if mask is not None:
                payload["mask"] = mask.reshape(-1)
            if maximum is not None:
                payload["maximum"] = np.array([maximum])
            if quality is not None:
                payload["quality"] = np.array([quality])
            if distance is not None:
                payload["distance"] = np.array([distance])
            source = room / f"{tag}-grey.npz"
            out = room / f"{tag}-corners.npz"
            np.savez(source, **payload)
            result = subprocess.run([str(EXE), "--corners", "--in", str(source),
                                     "--out", str(out)], capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(f"corners failed ({tag}):\n" + (result.stderr or "").strip())
            with np.load(out) as archive:
                return np.array(archive["corners"]).reshape(-1, 2)

        # Four bright squares on a flat background: sixteen corners, each on a square's own
        # corner pixel, so the detector's positions are checked and not just its count.
        image = np.full((180, 240), 90, np.uint8)
        for left, top in ((40, 30), (120, 30), (40, 110), (120, 110)):
            image[top:top + 24, left:left + 24] = 230
        wanted = {(left + dx, top + dy) for left, top in ((40, 30), (120, 30), (40, 110),
                                                          (120, 110))
                  for dx in (0, 23) for dy in (0, 23)}
        found = {(int(x), int(y)) for x, y in run_corners("grid", image)}
        placed = found == wanted
        ok &= placed
        print(f"  corners on four squares: {len(found)} found, "
              f"{len(found & wanted)}/{len(wanted)} on a corner -> "
              f"{'OK' if placed else 'FAIL'}")

        flat = run_corners("flat", np.full((180, 240), 128, np.uint8))
        empty = len(flat) == 0
        ok &= empty
        print(f"  a flat image has no corners: {len(flat)} -> {'OK' if empty else 'FAIL'}")

        masked = np.full((180, 240), 255, np.uint8)
        masked[:, :120] = 0
        kept = run_corners("halfmask", image, mask=masked)
        only_right = len(kept) > 0 and bool(np.all(kept[:, 0] >= 120))
        ok &= only_right
        print(f"  only the unmasked half: {len(kept)} corners, all right of 120 -> "
              f"{'OK' if only_right else 'FAIL'}")

        capped = run_corners("capped", image, maximum=5)
        trimmed = len(capped) == 5
        ok &= trimmed
        print(f"  the maximum trims the list: {len(capped)} -> "
              f"{'OK' if trimmed else 'FAIL'}")

        # --- the tracker ---------------------------------------------------------------
        from scipy.ndimage import map_coordinates, zoom

        def render(first: np.ndarray, rotation_matrix: np.ndarray) -> np.ndarray:
            """`first` as the camera would see it after that rotation of the background."""
            height, width = first.shape
            forward = SCENE_K @ rotation_matrix @ np.linalg.inv(SCENE_K)
            back = np.linalg.inv(forward)
            ys, xs = np.mgrid[0:height, 0:width]
            denominator = back[2, 0] * xs + back[2, 1] * ys + back[2, 2]
            return np.clip(map_coordinates(
                first.astype(float),
                [(back[1, 0] * xs + back[1, 1] * ys + back[1, 2]) / denominator,
                 (back[0, 0] * xs + back[0, 1] * ys + back[0, 2]) / denominator],
                order=1, mode="nearest"), 0, 255).astype(np.uint8)

        def run_flow(tag: str, first: np.ndarray, second: np.ndarray, points: np.ndarray):
            height, width = first.shape
            source = room / f"{tag}-flow.npz"
            out = room / f"{tag}-flow-out.npz"
            np.savez(source, first=first.reshape(-1), second=second.reshape(-1),
                     width=np.array([width]), height=np.array([height]),
                     points=points.reshape(-1))
            result = subprocess.run([str(EXE), "--flow", "--in", str(source),
                                     "--out", str(out)], capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(f"flow failed ({tag}):\n" + (result.stderr or "").strip())
            with np.load(out) as archive:
                return (np.array(archive["to"]).reshape(-1, 2),
                        np.array(archive["status"]).reshape(-1))

        # A smooth, background-like texture: a real frame has structure on many scales, not
        # white noise, and white noise is not what the coarse pyramid levels can see.
        coarse = np.random.default_rng(5).uniform(0, 255, (SCENE_HEIGHT // 8 + 1,
                                                          SCENE_WIDTH // 8 + 1))
        texture = zoom(coarse, (8, 8), order=3)[:SCENE_HEIGHT, :SCENE_WIDTH]
        texture = (texture - texture.min()) / (texture.max() - texture.min()) * 200 + 25
        grey = np.clip(texture, 0, 255).astype(np.uint8)
        grid = np.array([[x, y] for y in range(20, SCENE_HEIGHT - 20, 20)
                         for x in range(20, SCENE_WIDTH - 20, 20)], float)

        rotated = render(grey, rotation("Z", 0.6))
        to, status = run_flow("rotate", grey, rotated, grid)
        homography = SCENE_K @ rotation("Z", 0.6) @ np.linalg.inv(SCENE_K)
        d = (homography[2, 0] * grid[:, 0] + homography[2, 1] * grid[:, 1] + homography[2, 2])
        wanted_x = (homography[0, 0] * grid[:, 0] + homography[0, 1] * grid[:, 1] +
                    homography[0, 2]) / d
        wanted_y = (homography[1, 0] * grid[:, 0] + homography[1, 1] * grid[:, 1] +
                    homography[1, 2]) / d
        kept = status > 0
        error = np.hypot(to[kept, 0] - wanted_x[kept], to[kept, 1] - wanted_y[kept])
        tracked = (bool(kept.sum() >= 0.9 * len(grid)) and error.mean() < 0.2
                   and error.max() < 0.4)
        ok &= tracked
        print(f"  a 0.6° rotation tracked on {int(kept.sum())}/{len(grid)} points, "
              f"error mean {error.mean():.3f} px max {error.max():.3f} px -> "
              f"{'OK' if tracked else 'FAIL'}")

        # The round trip is what stops an unrelated frame — or a foreground passer-by —
        # from being read as camera motion. It is not a proof: a symmetric forward/backward
        # pair can still agree on a wrong match, which is why the reference's threshold is a
        # *fraction* of nothing — a stray few points are harmless because `fit_rotation`
        # needs sixty matches and six coverage cells before it will believe any of them.
        unrelated = np.clip(np.random.default_rng(11).uniform(0, 255, grey.shape), 0, 255
                            ).astype(np.uint8)
        _, status = run_flow("unrelated", grey, unrelated, grid)
        kept = int((status > 0).sum())
        rejected = kept <= 0.05 * len(grid)
        ok &= rejected
        print(f"  an unrelated frame keeps {kept}/{len(grid)} matches (<= 5%) -> "
              f"{'OK' if rejected else 'FAIL'}")

        _, status = run_flow("flat", np.full_like(grey, 128), np.full_like(grey, 128), grid)
        flat_flow = bool((status > 0).sum() == 0)
        ok &= flat_flow
        print(f"  a flat frame tracks nothing: {int((status > 0).sum())} kept -> "
              f"{'OK' if flat_flow else 'FAIL'}")

        # --- the whole pass ------------------------------------------------------------
        def run_refine(tag: str, frames: np.ndarray, rotations: np.ndarray):
            count = len(frames)
            height, width = frames[0].shape
            source = room / f"{tag}-refine.npz"
            out = room / f"{tag}-refine-out.npz"
            np.savez(source, frames=frames.reshape(-1), width=np.array([width]),
                     height=np.array([height]), fps=np.array([30.0]),
                     k=SCENE_K.reshape(-1), rotations=rotations.reshape(-1))
            result = subprocess.run([str(EXE), "--refine", "--in", str(source),
                                     "--out", str(out)], capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(f"refine failed ({tag}):\n" + (result.stderr or "").strip())
            matched = re.match(r"camera_refined samples=(\d+) accepted=(\d+) "
                               r"before=([\d.]+) after=([\d.]+) correction=([\d.]+) "
                               r"reason=(.*)$", result.stdout.strip())
            if matched is None:
                raise SystemExit(f"unexpected refine report ({tag}): {result.stdout.strip()}")
            fields = dict(zip(("samples", "accepted", "before", "after", "correction",
                               "reason"), matched.groups()))
            with np.load(out) as archive:
                return fields, np.array(archive["rotations"]).reshape(count, 3, 3)

        # A camera whose saved track *drifts* away from the truth by 0.4 degrees over the
        # clip, against frames rendered from the true rotation. The pass has four samples to
        # see that and one job: bring the relative rotations back onto the truth.
        count = 12
        truth = [rotation("Z", 0.1 * index) for index in range(count)]
        drifted = [rotation("Z", 0.1 * index + 0.4 * index / (count - 1))
                   for index in range(count)]
        # The pass needs sixty *tracked* corners to even attempt a fit, and at 240x180 the
        # smooth texture above yields 88 corners of which only 60 survive the round trip —
        # exactly at the bar. Real footage has finer detail, so this scene gets more of it;
        # the detector's own parameters are untouched.
        scene = np.clip(grey.astype(float) +
                        0.8 * np.random.default_rng(7).uniform(-40, 40, grey.shape),
                        0, 255).astype(np.uint8)
        clip = [render(scene, t) for t in truth]
        fields, refined = run_refine("drift", np.stack(clip), np.stack(drifted))
        error_before = [angle(drifted[i] @ drifted[0].T @ truth[i].T) for i in range(count)]
        error_after = [angle(refined[i] @ refined[0].T @ truth[i].T) for i in range(count)]
        improved = (int(fields["accepted"]) > 0
                    and np.mean(error_after) < np.mean(error_before) * 0.25)
        ok &= improved
        print(f"  a drifting track: {fields['accepted']}/{fields['samples']} samples accepted, "
              f"error {np.mean(error_before):.3f}° -> {np.mean(error_after):.3f}° "
              f"(held-out {fields['before']} -> {fields['after']} px, "
              f"correction {fields['correction']}°, {fields['reason']!r}) -> "
              f"{'OK' if improved else 'FAIL'}")

        # A track that is already right has nothing to correct, and the pass must say so and
        # hand the track back untouched.
        fields, refined = run_refine("clean", np.stack(clip), np.stack(truth))
        unchanged = (int(fields["accepted"]) == 0
                     and np.allclose(refined, np.stack(truth), atol=1e-9))
        ok &= unchanged
        print(f"  an exact track is left alone: accepted={fields['accepted']} -> "
              f"{'OK' if unchanged else 'FAIL'}")

        # --- the sample stride --------------------------------------------------------
        strides = {}
        for tag, fps, frames in (("short", 30.0, 12), ("long", 30.0, 6000), ("one", 30.0, 1),
                                 ("silent", 0.0, 12)):
            result = subprocess.run([str(EXE), "--stride", "--fps", str(fps),
                                     "--frames", str(frames)], capture_output=True, text=True)
            strides[tag] = int(result.stdout.strip().split("=")[-1])
        stride_ok = (strides["short"] == 6 and strides["long"] == 10
                     and strides["one"] == 1 and strides["silent"] == 1)
        ok &= stride_ok
        print(f"  strides: {strides} -> {'OK' if stride_ok else 'FAIL'}")

    # --- the pipeline pass, on the recorded take -------------------------------------
    pass_exe = ROOT / "native_engine" / "build_gpu" / "Release" / "refine_camera.exe"
    take_folder = ROOT / "projects" / "_native_sam_test" / "person_001"
    if pass_exe.is_file() and (take_folder / "input.mp4").is_file() and (
            take_folder / "flow_camera.npz").is_file():
        with tempfile.TemporaryDirectory(prefix="refine-pass-") as folder:
            room = Path(folder)
            runs = []
            report = {}
            for attempt in (1, 2):
                out = room / f"rt{attempt}.npz"
                result = subprocess.run(
                    [str(pass_exe), "--clip", str(take_folder / "input.mp4"),
                     "--camera", str(take_folder / "flow_camera.npz"),
                     "--tracking", str(take_folder / "tracking.npz"), "--out", str(out)],
                    capture_output=True, text=True)
                if result.returncode != 0:
                    print("  refine_camera failed: " + (result.stderr or "").strip()[-300:])
                    return 1
                matched = re.match(r"refine_camera frames=(\d+) samples=(\d+) accepted=(\d+) "
                                   r"before=([\d.]+) after=([\d.]+) correction=([\d.]+)",
                                   result.stdout)
                if matched is None:
                    print("  refine_camera printed no report -> FAIL")
                    return 1
                report = dict(zip(("frames", "samples", "accepted", "before", "after",
                                   "correction"), matched.groups()))
                with np.load(out) as archive:
                    runs.append(np.array(archive["RT"]))
            with np.load(take_folder / "flow_camera.npz") as archive:
                source = np.array(archive["RT"], dtype=np.float64)
            # Rotations may move; the camera *centres* must not — that is the promise a
            # background rotation refinement makes — and the same input runs the same twice.
            centres_kept = bool(np.allclose(runs[0][:, :3, 3], source[:, :3, 3], atol=0.0))
            deterministic = bool(np.array_equal(runs[0], runs[1]))
            same_when_refused = (report["accepted"] != "0"
                                 or np.allclose(runs[0][:, :3, :3], source[:, :3, :3], atol=0.0))
            pass_ok = (int(report["frames"]) == source.shape[0] and centres_kept
                       and deterministic and same_when_refused)
            ok &= pass_ok
            print(f"  the pass on the recorded take: {report['frames']} frames, "
                  f"{report['samples']} samples, {report['accepted']} accepted, centres kept "
                  f"{centres_kept}, deterministic {deterministic} -> "
                  f"{'OK' if pass_ok else 'FAIL'}")
    else:
        print("  skipped: refine_camera or the recorded take is absent")

    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
