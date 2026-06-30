"""Demo: what does SERIALIZING the plastic model actually buy us?

Short answer: when you restart, you KEEP everything the model learned about you,
instead of resetting to the generic backbone and re-climbing the learning curve.

The plastic model = a frozen "average person" backbone + a fast-weight matrix H
that continually adapts to ONE person as their voice drifts. H lives in RAM. All
the personalization is in H. Save/load H = remember the person across restarts.

This is the scenario we ALREADY proved plastic wins (a drifting voice, where the
frozen backbone goes stale -- see experiment.py --synthetic, ~77% error removed).
We adapt through the stream, then the app "restarts" partway:

    SAVED  (serialized): reload H -> keep tracking at the low, adapted error.
    NOT saved:           H resets to 0 -> snap back toward the STALE backbone's
                         error and have to re-learn the person all over again.

The gap right after the restart is exactly the personalization serialization
preserves. (It is robust: warm beats cold on every seed we try -- see the
robustness line printed at the end.)

    python3 demo_persist.py
"""
import argparse
import os
import tempfile

import numpy as np

import config
import fourier
import synth
from baseline import StaticModel
from plastic import PlasticModel

RESTART = 140      # clip index where the "app restarts" (drift is ~0.45 by here)
WINDOW = 40        # clips observed right after the restart


def _features(V, A, D, rng):
    return np.array([
        fourier.samples_to_features(synth.synth_clip(v, a, d, rng))
        for v, a, d in zip(V, A, D)
    ])


def _build(seed):
    """A drifting-voice person: calibration (no drift) + a stream that drifts.
    Returns the frozen backbone, the standardizer, and the standardized stream."""
    rng = np.random.default_rng(seed)
    Vc, Ac, Dc = synth.mood_trajectory(120, rng, drift_start=0.0, drift_end=0.0)
    Xc = _features(Vc, Ac, Dc, rng)
    Tc = np.stack([Vc, Ac], axis=1)
    mu, sd = Xc.mean(axis=0), Xc.std(axis=0) + config.EPS
    backbone = StaticModel(input_dim=config.FEATURE_DIM, seed=seed)
    backbone.train((Xc - mu) / sd, Tc)
    backbone.freeze()

    Vs, As, Ds = synth.mood_trajectory(221, rng, drift_start=0.0, drift_end=0.7)
    Xs = _features(Vs, As, Ds, rng)
    Ts = np.stack([Vs, As], axis=1)
    return backbone, mu, sd, (Xs - mu) / sd, Ts


def _pair(Z, T, mode):
    """Pair features with targets per prediction mode (mirrors experiment.py).
    infer-now     : predict THIS clip's mood from THIS clip   -> (Z, T)
    forecast-next : predict the NEXT clip's mood from THIS clip -> (Z[:-1], T[1:])"""
    if mode == "infer-now":
        return Z, T
    if mode == "forecast-next":
        return Z[:-1], T[1:]
    raise ValueError(f"unknown mode: {mode!r}")


def _adapt_to_restart(backbone, Z, T):
    """Use the app: adapt the plastic model over the clips before the restart."""
    m = PlasticModel(backbone)
    for i in range(RESTART):
        m.predict_and_adapt(Z[i], T[i])
    return m


def _post_restart_errors(model, Z, T):
    errs = []
    for j in range(RESTART, RESTART + WINDOW):
        y = model.predict_and_adapt(Z[j], T[j])
        errs.append(float(np.mean((y - T[j]) ** 2)))
    return np.array(errs)


def _smooth(s, w=6):
    """Running mean so the trend (not per-clip noise) is what we see/plot."""
    s = np.asarray(s, float)
    if len(s) < w:
        return s
    return np.convolve(s, np.ones(w) / w, mode="same")


def _ascii_overlay(cold, warm, width=58, height=12):
    """Top = high error (bad), bottom = low (good).
       o = COLD (not saved)   * = WARM (reloaded)   # = both in one cell."""
    n = len(cold)
    edges = np.linspace(0, n, width + 1).astype(int)

    def bucket(s):
        return np.array([s[edges[i]:edges[i + 1]].mean()
                         if edges[i + 1] > edges[i] else s[min(edges[i], n - 1)]
                         for i in range(width)])

    bc, bw = bucket(np.asarray(cold, float)), bucket(np.asarray(warm, float))
    hi = float(np.percentile(np.concatenate([bc, bw]), 95))   # winsorize the display scale
    lo = float(min(bc.min(), bw.min()))
    span = (hi - lo) or 1.0

    def row(v):
        return int(round((1 - min(max((v - lo) / span, 0.0), 1.0)) * (height - 1)))

    grid = [[" "] * width for _ in range(height)]
    for c in range(width):
        rc, rw = row(bc[c]), row(bw[c])
        grid[rc][c] = "o"
        grid[rw][c] = "#" if grid[rw][c] == "o" else "*"

    out = []
    for r, g in enumerate(grid):
        axis = f"{hi:5.2f}" if r == 0 else (f"{lo:5.2f}" if r == height - 1 else "     ")
        out.append(f"{axis} |" + "".join(g))
    out.append("      +" + "-" * width)
    out.append("       ^restart        clips after restart  ->")
    return "\n".join(out)


def _plot(cold_curve, warm_curve, out_png, pct, n_seeds, mode):
    """Save a PNG of the two post-restart error curves (matplotlib, headless)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    cold, warm = _smooth(cold_curve), _smooth(warm_curve)
    x = np.arange(len(cold))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvline(0, color="#888", ls="--", lw=1)
    ax.annotate("app restarts here", xy=(0, ax.get_ylim()[1]), xytext=(2, max(cold) * 0.92),
                color="#555", fontsize=9)
    ax.plot(x, cold, label="NOT saved  (H reset → relearn)", color="#d1495b", lw=2)
    ax.plot(x, warm, label="SAVED  (reloaded H → keeps tracking)", color="#2e86ab", lw=2)
    ax.fill_between(x, warm, cold, where=(cold >= warm), color="#d1495b", alpha=0.12)
    ax.set_xlabel("clips observed after the restart")
    ax.set_ylabel("MSE (lower = better)")
    ax.set_title(f"Serializing [{mode}]: ~{pct:.0f}% of cold-start error removed "
                 f"(avg of {n_seeds} seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


def _one_run(seed, mode):
    """Adapt to the restart, save, then resume two ways. Return per-clip error
    curves (cold, warm) over the window after the restart, plus the file size."""
    backbone, mu, sd, Z, T = _build(seed)
    Z, T = _pair(Z, T, mode)                  # infer-now vs forecast-next pairing
    adapted = _adapt_to_restart(backbone, Z, T)
    with tempfile.TemporaryDirectory() as d:
        path = adapted.save(os.path.join(d, "person.npz"), standardizer=(mu, sd))
        size_kb = os.path.getsize(path) / 1024
        warm = PlasticModel.load(path)        # reopened the app WITH the saved file
    cold = PlasticModel(backbone)             # reopened WITHOUT it -> H reset to 0
    return _post_restart_errors(cold, Z, T), _post_restart_errors(warm, Z, T), size_kb


def main():
    ap = argparse.ArgumentParser(description="show what serializing the plastic model buys")
    ap.add_argument("--mode", choices=["infer-now", "forecast-next"], default="infer-now",
                    help="infer-now: predict current mood; forecast-next: predict next clip's mood")
    args = ap.parse_args()
    mode = args.mode
    label = "infer" if mode == "infer-now" else "forecast"

    # Per-clip MSE is noisy, so average the curves over many seeds: this is both
    # the typical behaviour AND a clean signal (and it shows it isn't seed luck).
    seeds = list(range(1230, 1244))
    runs = [_one_run(s, mode) for s in seeds]
    size_kb = runs[0][2]
    cold_curve = np.mean([c for c, _, _ in runs], axis=0)
    warm_curve = np.mean([w for _, w, _ in runs], axis=0)
    c, w = float(cold_curve.mean()), float(warm_curve.mean())
    wins = sum(1 for cs, ws, _ in runs if ws.mean() < cs.mean())

    print("=" * 70)
    print(f"  Does serializing the plastic model help?  (restart: saved vs not)  [{mode}]")
    print("=" * 70)
    print(f"  saved file: {size_kb:.1f} KB  =  backbone + your learned H + standardizer")
    print(f"  curves averaged over {len(seeds)} independent people/seeds\n")
    print(_ascii_overlay(cold_curve, warm_curve))
    print("\n  legend:  o = NOT saved (H reset, relearn)   * = SAVED (reloaded H)\n")
    print(f"  mean error over the {WINDOW} clips right after the restart:")
    print(f"      NOT saved (cold): {c:.4f}   <- snapped back toward the stale backbone")
    print(f"      SAVED     (warm): {w:.4f}   <- kept everything it learned about you")
    pct = (c - w) / c * 100
    print(f"  ->  serialization removes {pct:.0f}% of the cold-start error.\n")
    print(f"  robustness: SAVED beats NOT-saved on {wins}/{len(seeds)} seeds (not luck).")
    png = _plot(cold_curve, warm_curve,
                os.path.join(config.RESULTS_DIR, f"persist_demo_{label}.png"),
                pct, len(seeds), mode)
    print(f"  graph -> {png}")
    print("=" * 70)


if __name__ == "__main__":
    main()
