"""The do-no-harm gate: the Pou's immune system (identity-independent)."""


def gains(before, after):
    return {k: after[k] - before[k] for k in before}


def accept(before, after, eps=1e-4):
    g = gains(before, after)
    improved = any(v > eps for v in g.values())
    regressed = any(v < -eps for v in g.values())
    return improved and not regressed


def total_gain(before, after):
    return sum(max(0.0, after[k] - before[k]) for k in before)
