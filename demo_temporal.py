"""Demo: memory of order. Can the model recall what came EARLIER in the stream?

In the full system the feed-forward model already decodes the CURRENT mood from a
clip (that is what baseline.py / plastic.py do). What no feed-forward model can do
is remember the ORDER -- what the mood was a few clips ago. That needs a loop.

So we test the memory component in isolation: feed the stream of (decoded) moods
into a frozen reservoir, and ask it to recall the mood from K clips ago.

    target_t = mood_{t-K}

The moods are independent from clip to clip, so the current mood tells you nothing
about mood_{t-K}: a memoryless readout can only guess the average. The reservoir
keeps a fading echo of recent moods, so it can reach back. We then show:
  * memory fades with how far back you reach (a finite memory depth), and
  * a bigger reservoir ("huge size") remembers further back.

    python3 demo_temporal.py
"""
import numpy as np

import config
from temporal import Reservoir, fit_readout, apply_readout

N = 4000                   # clips in the stream (>> reservoir size, so no overfit)
REG = 1e-2                 # readout ridge regularization
LAGS = range(1, 9)         # how far back we probe the memory


def _eval(inp, tgt, cut):
    """Train a linear readout on the first half, return test MSE on the second."""
    W = fit_readout(inp[:cut], tgt[:cut], reg=REG)
    return float(((apply_readout(W, inp[cut:]) - tgt[cut:]) ** 2).mean())


def _skill(readout_in, moods, k):
    """How well can we recall mood_{t-k} from `readout_in` at time t? (0..1)."""
    tgt = moods[:-k]                       # mood k steps ago
    inp = readout_in[k:]                   # aligned readout input at time t
    cut = len(inp) // 2
    floor = float(((tgt[cut:] - tgt[:cut].mean(0)) ** 2).mean())   # guess-the-mean
    err = _eval(inp, tgt, cut)
    return max(0.0, 1.0 - err / floor)


def _bar(frac, width=30):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "#" * n + "." * (width - n)


def main():
    rng = np.random.default_rng(config.SEED)
    # independent moods each clip -> the past is unknowable from the present
    moods = rng.uniform(-0.9, 0.9, (N, 2))

    res = Reservoir(n_inputs=2, n_reservoir=200, leak=0.3, spectral_radius=0.95,
                    seed=config.SEED)
    states = res.run(moods)

    K = 3
    print("=" * 60)
    print(f"  Memory of order: recall the mood from {K} clips ago")
    print("=" * 60)
    print("  readout input       recall skill")
    print(f"  current mood only   {_bar(_skill(moods, moods, K))} {_skill(moods, moods, K)*100:>3.0f}%  <- no memory")
    print(f"  reservoir state     {_bar(_skill(states, moods, K))} {_skill(states, moods, K)*100:>3.0f}%  <- remembers")
    print("\n  the snapshot is blind to the past; the loop reaches back.\n")

    print("  memory fades with how far back you reach (reservoir = 200):\n")
    print("   lag (clips ago)   recall skill")
    for k in range(1, 8):
        s = _skill(states, moods, k)
        print(f"      t-{k}            {_bar(s)} {s*100:>3.0f}%")

    print("\n  huge size = more total memory (capacity = summed recall, lags 1-8):\n")
    print("   reservoir size    memory capacity")
    for n_res in (5, 25, 100, 400):
        r = Reservoir(n_inputs=2, n_reservoir=n_res, leak=0.3, spectral_radius=0.95,
                      seed=config.SEED)
        states_n = r.run(moods)
        mc = sum(_skill(states_n, moods, k) for k in LAGS)
        print(f"     {n_res:>4} neurons     {_bar(mc / len(LAGS))} {mc:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
