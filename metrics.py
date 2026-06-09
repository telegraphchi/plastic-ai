"""Metrics + plotting for the static-vs-plastic comparison."""
import json
import os

import numpy as np

import config


def rolling_mean(errors, window=10):
    """Causal rolling mean (each point averages up to `window` prior points)."""
    errors = np.asarray(errors, dtype=np.float64)
    out = np.empty_like(errors)
    for i in range(len(errors)):
        lo = max(0, i - window + 1)
        out[i] = errors[lo:i + 1].mean()
    return out


def summarize(static_err, plastic_err, late_frac=0.5):
    """Compare the two models over the late portion of the stream."""
    static_err = np.asarray(static_err, dtype=np.float64)
    plastic_err = np.asarray(plastic_err, dtype=np.float64)
    cut = int(len(static_err) * (1.0 - late_frac))
    static_late = float(static_err[cut:].mean())
    plastic_late = float(plastic_err[cut:].mean())
    improvement = (static_late - plastic_late) / (static_late + config.EPS)
    return {
        "n": int(len(static_err)),
        "static_late": static_late,
        "plastic_late": plastic_late,
        "improvement": improvement,            # fraction of static error removed
        "plastic_beats": plastic_late < static_late,
    }


def plot_learning_curves(static_err, plastic_err, out_png, title, window=15):
    """Save a learning-curve PNG comparing rolling MSE of both models."""
    import matplotlib
    matplotlib.use("Agg")                      # headless / no display needed
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    s = rolling_mean(static_err, window)
    p = rolling_mean(plastic_err, window)
    x = np.arange(len(s))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, s, label="static (frozen)", color="#d1495b", lw=2)
    ax.plot(x, p, label="plastic (Hebbian)", color="#2e86ab", lw=2)
    ax.set_xlabel("observations seen (clips)")
    ax.set_ylabel(f"rolling MSE (window={window})")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return out_png


def write_summary(summary, out_json):
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    return out_json
