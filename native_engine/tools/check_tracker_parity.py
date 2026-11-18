"""Compare the numpy tracker against the vendored ultralytics one.

`mocap/tracker_numpy.py` replaces the ultralytics tracker in the people stage so
that stage stops importing torch. The two must agree on the decisions that matter:
how many people are found and which detections share an identity. The old tracker
feeds centre/size boxes into a top-left-parameterised internal box, which shifts
its Kalman state by half a box; that is self-consistent, so identities match, but
the absolute floats differ and only assignment agreement is comparable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARGS = dict(track_high_thresh=.5, track_low_thresh=.1, new_track_thresh=.6,
            track_buffer=60, match_thresh=.8, gmc_method='none', with_reid=True,
            proximity_thresh=.5, appearance_thresh=.25, fuse_score=True)


class Encoder:
    """Deterministic appearance features from the box geometry.

    The reference hands its encoder the staged `(x1, y1, w, h, idx)` rows while
    this tracker is called with the same rows, so both derive the same features.
    """

    def __init__(self, centre_based: bool):
        self.centre_based = centre_based

    def inference(self, image, boxes):
        boxes = np.asarray(boxes, np.float64).reshape(len(boxes), -1)[:, :4]
        if not len(boxes):
            return None
        if self.centre_based:
            centre = boxes[:, :2]
            width = np.clip(boxes[:, 2], 1, None)
        else:
            centre = (boxes[:, :2] + boxes[:, 2:]) / 2
            width = np.clip(boxes[:, 2] - boxes[:, 0], 1, None)
        phase = np.stack([centre[:, 0] / 400.0, centre[:, 1] / 600.0, width / 200.0], 1)
        features = np.concatenate([np.cos(phase), np.sin(phase),
                                   np.repeat(phase[:, :1], 6, axis=1)], axis=1)
        return (features / np.linalg.norm(features, axis=1, keepdims=True)).astype(np.float32)


def sequence(seed: int = 0, frames: int = 60):
    """Two people walking, crossing, with dropouts and weak detections."""
    generator = np.random.default_rng(seed)
    rows = []
    for frame in range(frames):
        detections = []
        for person, (x0, y0, vx, vy) in enumerate(((300, 400, 6, 0), (700, 420, -5, 1))):
            if person == 1 and 25 <= frame < 30:  # full occlusion
                continue
            centre = np.array([x0 + vx * frame, y0 + vy * frame]) + generator.normal(0, 2, 2)
            size = np.array([90, 210]) + generator.normal(0, 3, 2)
            score = 0.85 + generator.normal(0, .03)
            if frame in (12, 13, 40):
                score = 0.35  # weak detections exercise the second association stage
            box = np.array([centre[0] - size[0] / 2, centre[1] - size[1] / 2,
                            centre[0] + size[0] / 2, centre[1] + size[1] / 2])
            detections.append([*box, float(score), 0])
        rows.append(np.asarray(detections, np.float32) if detections
                    else np.zeros((0, 6), np.float32))
    return rows


def run_reference(frames):
    from types import SimpleNamespace
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT

    tracker = BOTSORT(SimpleNamespace(**ARGS), frame_rate=30)
    tracker.encoder = Encoder(centre_based=True)
    rows = []
    for detections in frames:
        boxes = Boxes(np.asarray(detections, np.float32).reshape(-1, 6), (1080, 1920))
        result = tracker.update(boxes, np.zeros((8, 8, 3), np.uint8))
        rows.append(np.asarray(result, np.float32).reshape(-1, 8))
    return rows


def run_numpy(frames):
    from types import SimpleNamespace

    from mocap.tracker_numpy import Tracker

    tracker = Tracker(SimpleNamespace(**ARGS), frame_rate=30)
    tracker.encoder = Encoder(centre_based=True)
    rows = []
    for detections in frames:
        detections = np.asarray(detections, np.float32).reshape(-1, 6)
        boxes = detections[:, :4]
        size = boxes[:, 2:] - boxes[:, :2]
        # Same rows the reference tracker builds: top-left/size plus a running index.
        staged = np.concatenate([boxes[:, :2], size, np.arange(len(boxes))[:, None]], axis=1)
        rows.append(tracker.update(staged, detections[:, 4], detections[:, 5]))
    return rows


def agreement(reference, ours):
    """Fraction of detections whose identity matches under a greedy id pairing."""
    pairs = {}
    total = matched = 0
    for left, right in zip(reference, ours):
        if not len(left) or not len(right):
            continue
        for row in left:
            centre = ((row[0] + row[2]) / 2, (row[1] + row[3]) / 2)
            distances = np.hypot((right[:, 0] + right[:, 2]) / 2 - centre[0],
                                 (right[:, 1] + right[:, 3]) / 2 - centre[1])
            index = int(np.argmin(distances))
            if distances[index] > 2:  # the same detection, not just a neighbour
                continue
            total += 1
            pairs.setdefault(int(row[4]), {}).setdefault(int(right[index, 4]), 0)
            pairs[int(row[4])][int(right[index, 4])] += 1
    mapping = {}
    for source in sorted(pairs, key=lambda key: -sum(pairs[key].values())):
        candidates = {target: count for target, count in pairs[source].items()
                      if target not in mapping.values()}
        if candidates:
            mapping[source] = max(candidates, key=candidates.get)
    for left, right in zip(reference, ours):
        for row in left:
            if not len(right):
                continue
            centre = ((row[0] + row[2]) / 2, (row[1] + row[3]) / 2)
            distances = np.hypot((right[:, 0] + right[:, 2]) / 2 - centre[0],
                                 (right[:, 1] + right[:, 3]) / 2 - centre[1])
            index = int(np.argmin(distances))
            if distances[index] > 2:
                continue
            matched += int(mapping.get(int(row[4])) == int(right[index, 4]))
    return (matched / total if total else 1.0), mapping


def main() -> int:
    for seed in (0, 1, 2):
        frames = sequence(seed)
        reference = run_reference(frames)
        ours = run_numpy(frames)
        score, mapping = agreement(reference, ours)
        ids_reference = sorted({int(row[4]) for frame in reference for row in frame})
        ids_ours = sorted({int(row[4]) for frame in ours for row in frame})
        same = all(left.shape == right.shape and np.allclose(left, right, atol=1e-5)
                   for left, right in zip(reference, ours))
        print("seed %d: tracks reference %d ours %d | identity agreement %.4f | identical %s"
              % (seed, len(ids_reference), len(ids_ours), score, same), flush=True)
        if score < 0.99 or not same:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
