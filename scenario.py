"""A concrete story to test the system: 'Maya's week'.

Maya records voice clips over 7 days. Monday is a calm calibration session used
to train the frozen static model (and seed the plastic backbone). Over the week
her mood follows a believable arc (a stressful midweek, then recovery) while her
*voice itself* gradually drifts (e.g. a cold changes how she sounds). We then
stream Tue..Sun through both models and compare them, day by day.

Run:   python3 scenario.py        # prints the week's story + saves a plot
"""
import os

import numpy as np

import config
import fourier
import metrics
import synth
from experiment import _fit_and_replay

# (label, base_valence, base_arousal, drift, n_clips, is_calibration)
#   valence: calm(-1) .. stressed(+1)   arousal: sleepy(-1) .. energized(+1)
#   drift ramps 0 -> 1 across the week (her voice slowly changes).
# NOTE: on the calibration day Maya speaks in MANY moods, so the static model
# learns the full mood->voice mapping at drift 0. That way the week's *drift* is
# the only thing that breaks the static model -- exactly what we want to test.
SCHEDULE = [
    ("Mon  varied calibration session", None, None, 0.00, 40, True),
    ("Tue  normal day",                  -0.2,  0.2, 0.15, 12, False),
    ("Wed  deadline stress",              0.6,  0.7, 0.35, 12, False),
    ("Thu  tense, voice getting rough",   0.7,  0.4, 0.55, 12, False),
    ("Fri  still wound up",               0.5,  0.5, 0.72, 12, False),
    ("Sat  winding down",                 0.0,  0.1, 0.88, 12, False),
    ("Sun  relaxed again",               -0.5, -0.2, 1.00, 12, False),
]

_NOISE = 0.10   # day-to-day clips wobble a bit around the day's base mood


def _build(seed):
    rng = np.random.default_rng(seed)
    calib_X, calib_T = [], []
    stream_X, stream_T, stream_day = [], [], []
    for label, base_v, base_a, drift, n, is_calib in SCHEDULE:
        for _ in range(n):
            if is_calib:
                # cover the whole mood range so the model learns the mapping
                v = float(rng.uniform(-0.85, 0.85))
                a = float(rng.uniform(-0.85, 0.85))
            else:
                v = float(np.clip(base_v + rng.normal(0, _NOISE), -1, 1))
                a = float(np.clip(base_a + rng.normal(0, _NOISE), -1, 1))
            feats = fourier.samples_to_features(synth.synth_clip(v, a, drift, rng))
            if is_calib:
                calib_X.append(feats)
                calib_T.append([v, a])
            else:
                stream_X.append(feats)
                stream_T.append([v, a])
                stream_day.append(label)
    return (np.array(calib_X), np.array(calib_T),
            np.array(stream_X), np.array(stream_T), stream_day)


def run(seed=config.SEED):
    """Run Maya's week; return overall stats + a per-day breakdown."""
    calib_X, calib_T, stream_X, stream_T, stream_day = _build(seed)
    summary = _fit_and_replay(calib_X, calib_T, stream_X, stream_T, seed)

    # Aggregate per-clip errors into per-day means, preserving day order.
    static_err = np.asarray(summary["static_err"])
    plastic_err = np.asarray(summary["plastic_err"])
    days = []
    for label in [s[0] for s in SCHEDULE if not s[5]]:
        idx = [i for i, d in enumerate(stream_day) if d == label]
        days.append({
            "label": label,
            "static_mse": float(static_err[idx].mean()),
            "plastic_mse": float(plastic_err[idx].mean()),
        })

    return {
        "static_late": summary["static_late"],
        "plastic_late": summary["plastic_late"],
        "improvement": summary["improvement"],
        "plastic_beats": summary["plastic_beats"],
        "days": days,
        "static_err": summary["static_err"],
        "plastic_err": summary["plastic_err"],
    }


def main():
    r = run()
    print("Maya's week -- can the model keep up as her voice drifts?\n")
    print(f"  {'day':32s}{'static MSE':>12s}{'plastic MSE':>13s}   winner")
    print("  " + "-" * 66)
    for d in r["days"]:
        winner = "plastic" if d["plastic_mse"] < d["static_mse"] else "static"
        print(f"  {d['label']:32s}{d['static_mse']:>12.3f}{d['plastic_mse']:>13.3f}   {winner}")
    print("  " + "-" * 66)
    print(f"  late-week mean: static {r['static_late']:.3f}  vs  plastic {r['plastic_late']:.3f}"
          f"   ({r['improvement'] * 100:.0f}% error removed)")

    png = metrics.plot_learning_curves(
        r["static_err"], r["plastic_err"],
        os.path.join(config.RESULTS_DIR, "scenario_maya.png"),
        "Maya's week: plastic vs static")
    print(f"\n  plot -> {png}")


if __name__ == "__main__":
    main()
