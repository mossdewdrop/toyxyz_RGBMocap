"""Fit the linear ARKit-52 <-> FLAME map (offline, build-time numpy only).

The face stage writes two representations of one performance: the ARKit-52 weight track
(face_arkit.json) and, with the SMIRK backend, the FLAME coefficients (flame_coeff.npz).
This fits an affine map between them by ridge regression over real takes, so ARKit data can
drive the native FLAME head and FLAME data can drive an ARKit rig.

Target vector the map speaks (55 dims), the only head controls FLAME can express (it has no
eyeballs and SMIRK leaves neck/eye pose neutral):
    [expression betas 300:350 (50) | jaw rotation pose[6:9] (3) | eyelid L, R (2)]

Outputs (models/face/arkit_flame_map.npz), both in original units, c = x @ W + b:
    a2f_W (52, 55)  a2f_b (55)    ARKit -> FLAME   (drives the FLAME head from ARKit)
    f2a_W (55, 52)  f2a_b (52)    FLAME -> ARKit   (drives an ARKit rig from FLAME)

usage:
    python tools/face_map_fit.py --pair face_arkit.json flame_coeff.npz \
        [--pair ...] --out models/face/arkit_flame_map.npz

A channel that never varies in the takes (an ARKit weight this stage never drives, an
expression beta that stays put) carries no information: it is masked out of the regression
rather than standardized to unit variance (which would amplify pure noise), and its column
is left at zero so it predicts the mean. The headline R^2 is averaged over the *active*
outputs only; the sidecar reports both the active average and the full per-output table so
the map's real reach is visible. The map is linear and only as good as the takes'
expression coverage: more, more varied takes widen the valid range.
"""
import argparse
import json
import sys

import numpy as np

# Apple's ARKit 1.0 set, alphabetical — the map's input order (mirrors face_arkit::canonical).
CANONICAL = [
    "browDown_L", "browDown_R", "browInnerUp", "browOuterUp_L", "browOuterUp_R",
    "cheekPuff", "cheekSquint_L", "cheekSquint_R",
    "eyeBlink_L", "eyeBlink_R", "eyeLookDown_L", "eyeLookDown_R", "eyeLookIn_L",
    "eyeLookIn_R", "eyeLookOut_L", "eyeLookOut_R", "eyeLookUp_L", "eyeLookUp_R",
    "eyeSquint_L", "eyeSquint_R", "eyeWide_L", "eyeWide_R",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimple_L", "mouthDimple_R", "mouthFrown_L", "mouthFrown_R",
    "mouthFunnel", "mouthLeft", "mouthLowerDown_L", "mouthLowerDown_R", "mouthPress_L",
    "mouthPress_R", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmile_L", "mouthSmile_R",
    "mouthStretch_L", "mouthStretch_R", "mouthUpperUp_L", "mouthUpperUp_R",
    "noseSneer_L", "noseSneer_R", "tongueOut"]
N_ARKIT = len(CANONICAL)
N_FLAME = 55
EXPR = slice(0, 50)
JAW = slice(50, 53)
EYELID = slice(53, 55)
# A channel whose std is below this carried no motion in the takes: masked, not fit.
ACTIVE_EPS = 1e-3


def key(name):
    """Side-aware comparison key, identical to face_arkit::key in C++."""
    flat = "".join(c for c in name.lower() if c not in "_- .")
    side = ""
    for suffix in ("left", "right"):
        if flat.endswith(suffix) and len(flat) > len(suffix):
            side = suffix
            flat = flat[:-len(suffix)]
            break
    if not side and len(flat) > 1 and flat[-1] in "lr":
        side = "left" if flat[-1] == "l" else "right"
        flat = flat[:-1]
    return flat + "|" + side


def load_pair(arkit_path, coeff_path):
    """(frames x 52 ARKit weights in canonical order, frames x 55 FLAME controls)."""
    with open(arkit_path, "r", encoding="utf-8") as handle:
        doc = json.load(handle)
    names = doc["names"]
    weights = np.asarray(doc["weights"], dtype=np.float64)       # frames x len(names)
    # Reorder the file's weights into canonical order, matching by the side-aware key so a
    # custom vocabulary still aligns; a canonical name the file lacks stays 0.
    columns = {key(name): index for index, name in enumerate(names)}
    x = np.zeros((weights.shape[0], N_ARKIT), dtype=np.float64)
    for slot, name in enumerate(CANONICAL):
        index = columns.get(key(name))
        if index is not None and index < weights.shape[1]:
            x[:, slot] = weights[:, index]

    coeff = np.load(coeff_path)
    betas = np.asarray(coeff["betas"], dtype=np.float64)         # frames x 350
    pose = np.asarray(coeff["pose"], dtype=np.float64)           # frames x 15
    eyelid = np.asarray(coeff["eyelid"], dtype=np.float64)       # frames x 2
    if betas.shape[1] < 350:
        raise SystemExit("%s: betas must be frames x >=350" % coeff_path)
    frames = min(x.shape[0], betas.shape[0], pose.shape[0], eyelid.shape[0])
    y = np.zeros((frames, N_FLAME), dtype=np.float64)
    y[:, EXPR] = betas[:frames, 300:350]
    y[:, JAW] = pose[:frames, 6:9]
    y[:, EYELID] = eyelid[:frames, 0:2]
    return x[:frames], y


def standardize(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-9] = 1.0
    return (matrix - mean) / std, mean, std


def fit_affine(x, y, lam, x_active=None, y_active=None):
    """Ridge on the active dims only, folded back to c = x @ W + b in original units.

    Inactive input columns get a zero row (no signal to map from); inactive output columns
    get W=0 and b=their mean (the best a constant channel can do). Reinjecting standardized
    noise from a near-constant column is what makes an unmasked fit overfit."""
    xs, mx, sx = standardize(x)
    ys, my, sy = standardize(y)
    n_in, n_out = x.shape[1], y.shape[1]
    if x_active is None:
        x_active = np.ones(n_in, dtype=bool)
    if y_active is None:
        y_active = np.ones(n_out, dtype=bool)
    w = np.zeros((n_in, n_out), dtype=np.float64)
    b = my.copy()                                  # inactive outputs predict the mean
    xa = np.where(x_active)[0]
    ya = np.where(y_active)[0]
    if len(xa) and len(ya):
        xa_s = xs[:, xa]
        ya_s = ys[:, ya]
        gram = xa_s.T @ xa_s + lam * np.eye(len(xa))
        ws = np.linalg.solve(gram, xa_s.T @ ya_s)
        w[np.ix_(xa, ya)] = ws * sy[ya][None, :] / sx[xa][:, None]
        b[ya] = my[ya] - (mx[xa] / sx[xa]) @ (ws * sy[ya][None, :])
    return w, b


def r2_per_output(truth, pred, active):
    """Per-output R^2; a constant (inactive) truth is reported as NaN (undefined)."""
    residual = ((truth - pred) ** 2).sum(axis=0)
    total = ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)
    out = np.full(truth.shape[1], np.nan)
    live = active & (total >= 1e-12)
    out[live] = 1.0 - residual[live] / total[live]
    return out


def evaluate(x, y, lam, x_active, y_active):
    """Held-out R^2: leave-one-block-out over contiguous time blocks (no frame leakage)."""
    folds = 5 if len(x) >= 10 else 2
    edges = np.linspace(0, len(x), folds + 1, dtype=int)
    pred = np.zeros_like(y)
    for index in range(folds):
        lo, hi = edges[index], edges[index + 1]
        mask = np.ones(len(x), dtype=bool)
        mask[lo:hi] = False
        if mask.sum() < int(x_active.sum()):
            # Not enough held-in rows to fit: predict the fold's own mean.
            pred[lo:hi] = y[lo:hi].mean(axis=0)
            continue
        w, b = fit_affine(x[mask], y[mask], lam, x_active, y_active)
        pred[lo:hi] = x[lo:hi] @ w + b
    return r2_per_output(y, pred, y_active)


def evaluate_random(x, y, lam, x_active, y_active, seed=0):
    """Random-shuffle k-fold held-out R^2 (within-manifold accuracy). Adjacent frames are
    correlated, so this overstates cross-segment generalization; reported alongside the
    block number, which understates it, to bracket the map's real reach on one take."""
    folds_n = 5 if len(x) >= 10 else 2
    order = np.random.default_rng(seed).permutation(len(x))
    chunks = np.array_split(order, folds_n)
    pred = np.zeros_like(y)
    for held in chunks:
        mask = np.ones(len(x), dtype=bool)
        mask[held] = False
        w, b = fit_affine(x[mask], y[mask], lam, x_active, y_active)
        pred[held] = x[held] @ w + b
    return r2_per_output(y, pred, y_active)


def main():
    parser = argparse.ArgumentParser(description="Fit the ARKit-52 <-> FLAME affine map")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("ARKIT", "COEFF"),
                        required=True, help="face_arkit.json and flame_coeff.npz of one take")
    parser.add_argument("--out", default="models/face/arkit_flame_map.npz")
    parser.add_argument("--report", default="", help="sidecar json (default <out>.json)")
    parser.add_argument("--lambda-a2f", type=float, default=0.0,
                        help="ridge lambda for ARKit->FLAME (0 = choose by held-out R^2)")
    parser.add_argument("--lambda-f2a", type=float, default=0.0)
    parser.add_argument("--jaw-anchor", dest="jaw_anchor", action="store_true",
                        help="anchor the jaw block through the origin on jawOpen (default)")
    parser.add_argument("--no-jaw-anchor", dest="jaw_anchor", action="store_false",
                        help="keep the plain ridge jaw block instead of the anchored one")
    parser.set_defaults(jaw_anchor=True)
    args = parser.parse_args()

    xs, ys = [], []
    for arkit_path, coeff_path in args.pair:
        x, y = load_pair(arkit_path, coeff_path)
        print("pair %s: %d frames" % (arkit_path, len(x)))
        xs.append(x)
        ys.append(y)
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    print("total %d frames, %d ARKit in, %d FLAME out" % (len(x), N_ARKIT, N_FLAME))

    # Active dims: channels that actually move in the takes. Everything else is masked out.
    x_active = x.std(axis=0) > ACTIVE_EPS
    y_active = y.std(axis=0) > ACTIVE_EPS
    print("active: %d/%d ARKit in, %d/%d FLAME out" %
          (int(x_active.sum()), N_ARKIT, int(y_active.sum()), N_FLAME))

    grid = [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]

    def active_mean(r2, mask):
        live = r2[~np.isnan(r2)]
        return float(np.mean(live)) if live.size else float("nan")

    def choose(x_in, y_in, x_act, y_act, fixed):
        # Pick lambda by the mean of the block and random held-out R^2: the block number is
        # pessimistic (expression drifts across the clip), the random number optimistic
        # (temporal autocorrelation), and their average is the least biased single choice.
        def pair(lam):
            blk = evaluate(x_in, y_in, lam, x_act, y_act)
            rnd = evaluate_random(x_in, y_in, lam, x_act, y_act)
            return blk, rnd, 0.5 * (active_mean(blk, y_act) + active_mean(rnd, y_act))
        if fixed > 0.0:
            blk, rnd, _ = pair(fixed)
            return fixed, blk, rnd
        best = (grid[0], None, None, -np.inf)
        for lam in grid:
            blk, rnd, score = pair(lam)
            if score > best[3]:
                best = (lam, blk, rnd, score)
        return best[0], best[1], best[2]

    lam_a2f, blk_a2f, rnd_a2f = choose(x, y, x_active, y_active, args.lambda_a2f)
    lam_f2a, blk_f2a, rnd_f2a = choose(y, x, y_active, x_active, args.lambda_f2a)
    print("a2f lambda=%.4g block R^2=%.3f random R^2=%.3f" %
          (lam_a2f, active_mean(blk_a2f, y_active), active_mean(rnd_a2f, y_active)))
    print("f2a lambda=%.4g block R^2=%.3f random R^2=%.3f" %
          (lam_f2a, active_mean(blk_f2a, x_active), active_mean(rnd_f2a, x_active)))

    a2f_w, a2f_b = fit_affine(x, y, lam_a2f, x_active, y_active)
    f2a_w, f2a_b = fit_affine(y, x, lam_f2a, y_active, x_active)

    if args.jaw_anchor:
        # The jaw is the one output with a known physical driver and a known rest: its rotation
        # is (near) zero when the mouth is closed, i.e. when jawOpen is zero. A 52-input ridge
        # over collinear channels scrambles it onto smile/brow (evidence: a multi-take fit drove
        # jaw_z mostly from mouthSmile_R and blew up on held-out speakers). So anchor the jaw
        # block through the origin on jawOpen alone: jaw = a * jawOpen, a by least squares with
        # no intercept. This guarantees jawOpen=0 -> jaw=0 (the mouth closes) while still
        # calibrating the opening scale from the data.
        jw = CANONICAL.index("jawOpen")
        xf = x[:, jw:jw + 1]
        coef = np.linalg.solve(xf.T @ xf + 1e-2 * np.eye(1), xf.T @ y[:, JAW])   # (1, 3)
        a2f_w[:, JAW] = 0.0
        a2f_w[jw, JAW] = coef[0]
        a2f_b[JAW] = 0.0
        print("jaw anchored through origin on jawOpen: a=%s" % np.round(coef[0], 4))

    np.savez(args.out,
             a2f_W=a2f_w.astype(np.float32), a2f_b=a2f_b.astype(np.float32),
             f2a_W=f2a_w.astype(np.float32), f2a_b=f2a_b.astype(np.float32))

    # Coverage: an ARKit channel the takes never excited (near-zero variance) cannot drive
    # anything — it is masked and its fit column stays zero. Reported so the map's reach is
    # visible rather than implied.
    coverage = x.std(axis=0)
    excited = [CANONICAL[i] for i in range(N_ARKIT) if coverage[i] > ACTIVE_EPS]
    flame_names = (["expr_%02d" % i for i in range(50)] +
                   ["jaw_x", "jaw_y", "jaw_z", "eyelid_L", "eyelid_R"])

    def table(r2):
        return {flame_names[i]: (None if np.isnan(r2[i]) else round(float(r2[i]), 4))
                for i in range(N_FLAME)}

    def table_arkit(r2):
        return {CANONICAL[i]: (None if np.isnan(r2[i]) else round(float(r2[i]), 4))
                for i in range(N_ARKIT)}

    report = {
        "schema": "rgbmocap.arkitflame/1",
        "frames": int(len(x)),
        "pairs": [p[0] for p in args.pair],
        "arkit_names": CANONICAL,
        "flame_names": flame_names,
        "active": {"arkit_in": excited,
                   "flame_out": [flame_names[i] for i in range(N_FLAME) if y_active[i]]},
        "mean_r2_active": {
            "a2f_block": round(active_mean(blk_a2f, y_active), 4),
            "a2f_random": round(active_mean(rnd_a2f, y_active), 4),
            "f2a_block": round(active_mean(blk_f2a, x_active), 4),
            "f2a_random": round(active_mean(rnd_f2a, x_active), 4)},
        "note": "block = contiguous time blocks, the pessimistic cross-segment bound; "
                "random = shuffled frames, the optimistic within-manifold bound (temporal "
                "autocorrelation). One take cannot pin cross-take generalization between them.",
        "lambda_a2f": lam_a2f, "lambda_f2a": lam_f2a,
        "held_out_r2_a2f": table(blk_a2f),
        "held_out_r2_f2a": table_arkit(blk_f2a),
        "arkit_excited": excited,
        "arkit_unexcited": [n for n in CANONICAL if n not in excited],
    }
    report_path = args.report or (args.out + ".json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print("wrote %s and %s" % (args.out, report_path))
    print("ARKit channels excited by the data: %d/%d" % (len(excited), N_ARKIT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
