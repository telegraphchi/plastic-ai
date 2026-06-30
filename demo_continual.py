"""Demo: training the temporal model CONTINUOUSLY (online), and why it matters.

The reservoir (the memory loop) is frozen -- we never train it. Only the readout
learns. Two ways to train that readout:

    batch-once : fit it on an early chunk, then freeze it (offline).
    continual  : update it on every clip as it streams in (RLS), forever.

To show the difference we make the WORLD DRIFT: the rule linking the recent past
to the answer slowly rotates over time,

    target_t = cos(theta_t)*u_{t-1} + sin(theta_t)*u_{t-2}   (theta: 0 -> pi)

The reservoir always remembers u_{t-1}, u_{t-2}; the question is whether the
readout keeps up. The batch-once readout is stuck on the early rule and goes
stale (worse than guessing). The continual readout tracks the drift and stays
accurate -- the same "plastic beats static" lesson, now for online training.

    python3 demo_continual.py
"""
import numpy as np

import config
from temporal import Reservoir, OnlineReadout, fit_readout, apply_readout

N = 3000               # clips in the stream
FORGET = 0.99          # RLS forgetting factor (recent clips count more)


def _roll(e, w=120):
    return np.convolve(np.asarray(e, float), np.ones(w) / w, mode="same")


def _overlay(batch, cont, width=58, height=11):
    """o = batch-once (frozen)   * = continual (online)   top = high error."""
    b, c = _roll(batch), _roll(cont)
    n = len(b)
    edges = np.linspace(0, n, width + 1).astype(int)
    bk = lambda s: np.array([s[edges[i]:edges[i + 1]].mean() for i in range(width)])
    bb, cc = bk(b), bk(c)
    hi = float(np.percentile(np.concatenate([bb, cc]), 98))
    lo = float(min(bb.min(), cc.min()))
    span = (hi - lo) or 1.0
    row = lambda v: int(round((1 - min(max((v - lo) / span, 0), 1)) * (height - 1)))
    grid = [[" "] * width for _ in range(height)]
    for x in range(width):
        grid[row(bb[x])][x] = "o"
        rc = row(cc[x])
        grid[rc][x] = "#" if grid[rc][x] == "o" else "*"
    out = []
    for r, g in enumerate(grid):
        axis = f"{hi:5.2f}" if r == 0 else (f"{lo:5.2f}" if r == height - 1 else "     ")
        out.append(f"{axis} |" + "".join(g))
    out.append("      +" + "-" * width)
    out.append("       stream over time  ->   (the rule drifts as we go)")
    return "\n".join(out)


def main():
    rng = np.random.default_rng(config.SEED)
    u = rng.uniform(-1.0, 1.0, N)
    theta = np.linspace(0.0, np.pi, N)                       # the rule rotates
    tgt = np.array([np.cos(theta[t]) * u[t - 1] + np.sin(theta[t]) * u[t - 2]
                    for t in range(2, N)])

    res = Reservoir(n_inputs=1, n_reservoir=120, leak=0.5, spectral_radius=0.9,
                    seed=config.SEED)
    S = res.run(u[:, None])[2:]                              # memory of u[t-1], u[t-2]...
    floor = float(tgt.var())                                 # guess-the-mean error

    # batch-once: fit on the first 20% of the stream, then frozen forever
    cut = int(0.2 * len(S))
    Wb = fit_readout(S[:cut], tgt[:cut], reg=1e-3)
    batch_err = (apply_readout(Wb, S).ravel() - tgt) ** 2

    # continual: RLS update on every clip
    ro = OnlineReadout(n_features=S.shape[1], n_outputs=1, lam=FORGET, delta=1e-2)
    cont_err = np.array([float((ro.update(S[i], [tgt[i]])[0] - tgt[i]) ** 2)
                         for i in range(len(S))])

    lo = int(0.7 * len(S))
    print("=" * 70)
    print("  Training the readout continuously (online) vs once (batch)")
    print("=" * 70)
    print(f"  guess-the-mean floor: {floor:.3f}\n")
    print(_overlay(batch_err, cont_err))
    print("\n  legend:  o = batch-once (frozen)   * = continual (online RLS)\n")
    print(f"  late-stream MSE (last 30% of clips):")
    print(f"      batch-once (frozen): {batch_err[lo:].mean():.4f}   <- stale, worse than the floor")
    print(f"      continual  (online): {cont_err[lo:].mean():.4f}   <- tracked the drifting rule\n")

    # the forgetting factor knob: how much of the past to keep
    print("  the forgetting factor lambda (how fast old clips fade):\n")
    print("     lambda     late-stream MSE")
    for lam in (1.0, 0.999, 0.99):
        r = OnlineReadout(n_features=S.shape[1], n_outputs=1, lam=lam, delta=1e-2)
        e = np.array([float((r.update(S[i], [tgt[i]])[0] - tgt[i]) ** 2) for i in range(len(S))])
        note = "  (remembers all -> sluggish)" if lam == 1.0 else ""
        print(f"     {lam:<5}      {e[lo:].mean():.4f}{note}")
    print("\n  trade-off: smaller lambda tracks faster, but too small (~<0.98 here)")
    print("  destabilises RLS (covariance windup) -- 0.99 is the sweet spot.")
    print("=" * 70)


if __name__ == "__main__":
    main()
