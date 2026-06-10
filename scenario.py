"""Concrete stories to test the system.

Two scenarios, each a readable day-by-day narrative:

  SCHEDULE          'Maya's week'  -- her voice drifts steadily away from the
                    calibration day; tests that the plastic model keeps tracking
                    while the frozen static model goes stale.

  RECOVERY_SCHEDULE 'voice comes back' -- her voice drifts away THEN returns to
                    normal; tests that the plastic model re-adapts (thanks to the
                    decay term) instead of getting permanently stuck on the stale
                    personal weights it learned at peak drift.

Run:   python3 scenario.py              # Maya's week
       python3 scenario.py --recovery   # drift rises then falls back
"""
import argparse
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

# Drift rises to a peak then falls back to 0 (her voice returns to normal).
RECOVERY_SCHEDULE = [
    ("Day0  varied calibration session",  None, None, 0.00, 40, True),
    ("Day1  voice starts to change",      -0.2,  0.2, 0.30, 12, False),
    ("Day2  more change",                  0.3,  0.4, 0.60, 12, False),
    ("Day3  peak voice change",            0.4,  0.5, 0.90, 12, False),
    ("Day4  voice improving",              0.2,  0.3, 0.60, 12, False),
    ("Day5  almost normal",               -0.1,  0.1, 0.30, 12, False),
    ("Day6  voice fully back to normal",  -0.3,  0.0, 0.00, 12, False),
]

_NOISE = 0.10   # day-to-day clips wobble a bit around the day's base mood


def _slug(label):
    """A filesystem-safe version of a day label, e.g. 'Wed  deadline' -> 'Wed_deadline'."""
    return "_".join(label.split())


def _build(seed, schedule, save_dir=None):
    rng = np.random.default_rng(seed)
    calib_X, calib_T = [], []
    stream_X, stream_T, stream_day = [], [], []
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    i = 0
    for label, base_v, base_a, drift, n, is_calib in schedule:
        for _ in range(n):
            if is_calib:
                # cover the whole mood range so the model learns the mapping
                v = float(rng.uniform(-0.85, 0.85))
                a = float(rng.uniform(-0.85, 0.85))
            else:
                v = float(np.clip(base_v + rng.normal(0, _NOISE), -1, 1))
                a = float(np.clip(base_a + rng.normal(0, _NOISE), -1, 1))
            clip = synth.synth_clip(v, a, drift, rng)
            if save_dir is not None:                       # save the actual voice data
                fourier.write_wav(os.path.join(save_dir, f"{i:03d}_{_slug(label)}.wav"), clip)
            feats = fourier.samples_to_features(clip)
            if is_calib:
                calib_X.append(feats)
                calib_T.append([v, a])
            else:
                stream_X.append(feats)
                stream_T.append([v, a])
                stream_day.append(label)
            i += 1
    return (np.array(calib_X), np.array(calib_T),
            np.array(stream_X), np.array(stream_T), stream_day)


def run(seed=config.SEED, schedule=SCHEDULE, save_dir=None):
    """Run a scenario; return overall stats + a per-day breakdown.

    If save_dir is given, every generated voice clip is written there as a WAV.
    """
    calib_X, calib_T, stream_X, stream_T, stream_day = _build(seed, schedule, save_dir)
    summary = _fit_and_replay(calib_X, calib_T, stream_X, stream_T, seed)

    # Aggregate per-clip errors into per-day means, preserving day order.
    static_err = np.asarray(summary["static_err"])
    plastic_err = np.asarray(summary["plastic_err"])
    days = []
    for label in [s[0] for s in schedule if not s[5]]:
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


def run_recovery(seed=config.SEED, save_dir=None):
    """Run the 'voice comes back' scenario (drift rises then falls)."""
    return run(seed, RECOVERY_SCHEDULE, save_dir)


def _print_story(r, headline):
    print(headline + "\n")
    print(f"  {'day':32s}{'static MSE':>12s}{'plastic MSE':>13s}   winner")
    print("  " + "-" * 66)
    for d in r["days"]:
        winner = "plastic" if d["plastic_mse"] < d["static_mse"] else "static"
        print(f"  {d['label']:32s}{d['static_mse']:>12.3f}{d['plastic_mse']:>13.3f}   {winner}")
    print("  " + "-" * 66)
    print(f"  late mean: static {r['static_late']:.3f}  vs  plastic {r['plastic_late']:.3f}"
          f"   ({r['improvement'] * 100:.0f}% error removed)")


def main():
    ap = argparse.ArgumentParser(description="story-driven scenario test")
    ap.add_argument("--recovery", action="store_true",
                    help="drift rises then falls back to normal (re-adaptation test)")
    args = ap.parse_args()

    name = "recovery" if args.recovery else "maya"
    clips_dir = os.path.join(config.RESULTS_DIR, "scenario_clips", name)
    if args.recovery:
        r = run_recovery(save_dir=clips_dir)
        _print_story(r, "Voice comes back -- does the plastic model get stuck, or re-adapt?")
        title = "Voice recovery: plastic vs static"
    else:
        r = run(save_dir=clips_dir)
        _print_story(r, "Maya's week -- can the model keep up as her voice drifts?")
        title = "Maya's week: plastic vs static"

    png = metrics.plot_learning_curves(
        r["static_err"], r["plastic_err"],
        os.path.join(config.RESULTS_DIR, f"scenario_{name}.png"), title)
    n_clips = len([f for f in os.listdir(clips_dir) if f.endswith(".wav")])
    print(f"\n  plot   -> {png}")
    print(f"  voices -> {clips_dir}/  ({n_clips} clips)")


if __name__ == "__main__":
    main()
