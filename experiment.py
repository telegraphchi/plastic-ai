"""Experiment harness: replay clips through the static and plastic models.

Two entry points:
  run_synthetic(...)  -- self-contained, mic-free; proves "plastic beats static"
                         on synthetic voice-like data with drift.
  run_from_data(dir)  -- replays real recorded clips (clips/labels.csv).

In both cases: the first clips are the calibration session used to train the
frozen static model (and seed the plastic backbone); the remaining clips are
streamed in order -- the static model only predicts, the plastic model predicts
then Hebbian-adapts. We record per-clip MSE for each and compare the late window.
"""
import argparse
import csv
import os

import numpy as np

import config
import fourier
import metrics
import synth
from baseline import StaticModel
from plastic import PlasticModel


def _standardizer(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + config.EPS
    return mu, sd


def _replay(static_model, plastic_model, X, T):
    """Stream (X, T) through both models; return per-clip MSE lists."""
    static_err, plastic_err = [], []
    for i in range(len(X)):
        sp = static_model.predict(X[i])
        static_err.append(float(np.mean((sp - T[i]) ** 2)))
        pp = plastic_model.predict_and_adapt(X[i], T[i])
        plastic_err.append(float(np.mean((pp - T[i]) ** 2)))
    return static_err, plastic_err


def _apply_mode(X, T, mode):
    """Pair features with targets according to the prediction mode.

    infer-now      : predict THIS clip's mood from THIS clip   -> (X, T)
    forecast-next  : predict the NEXT clip's mood from THIS clip -> (X[:-1], T[1:])
    """
    if mode == "infer-now":
        return X, T
    if mode == "forecast-next":
        return X[:-1], T[1:]
    raise ValueError(f"unknown mode: {mode!r}")


def _fit_and_replay(X_calib, T_calib, X_stream, T_stream, seed, mode="infer-now"):
    """Standardize, train+freeze static, then replay the stream through both."""
    X_calib, T_calib = _apply_mode(X_calib, T_calib, mode)
    X_stream, T_stream = _apply_mode(X_stream, T_stream, mode)

    mu, sd = _standardizer(X_calib)
    Xc = (X_calib - mu) / sd
    static_model = StaticModel(input_dim=config.FEATURE_DIM, seed=seed)
    static_model.train(Xc, T_calib)
    static_model.freeze()
    plastic_model = PlasticModel(static_model)

    Xs = (X_stream - mu) / sd
    static_err, plastic_err = _replay(static_model, plastic_model, Xs, T_stream)
    summary = metrics.summarize(static_err, plastic_err)
    summary["mode"] = mode
    summary["static_err"] = static_err
    summary["plastic_err"] = plastic_err
    summary["_model"] = plastic_model               # the adapted model (for --save-model)
    summary["_standardizer"] = (mu, sd)
    return summary


def run_synthetic(seed=config.SEED, n_calib=120, n_stream=220, mode="infer-now"):
    """Generate a synthetic person and run the comparison."""
    rng = np.random.default_rng(seed)

    def clips_to_features(V, A, D):
        return np.array([
            fourier.samples_to_features(synth.synth_clip(v, a, d, rng))
            for v, a, d in zip(V, A, D)
        ])

    Vc, Ac, Dc = synth.mood_trajectory(n_calib, rng, drift_start=0.0, drift_end=0.0)
    X_calib = clips_to_features(Vc, Ac, Dc)
    T_calib = np.stack([Vc, Ac], axis=1)

    # Test stream: the person's voice drifts over the session.
    Vs, As, Ds = synth.mood_trajectory(n_stream, rng, drift_start=0.0, drift_end=1.0)
    X_stream = clips_to_features(Vs, As, Ds)
    T_stream = np.stack([Vs, As], axis=1)

    return _fit_and_replay(X_calib, T_calib, X_stream, T_stream, seed, mode)


def _load_recorded(data_dir):
    """Load (features, targets) from clips/labels.csv, sorted by timestamp."""
    csv_path = os.path.join(data_dir, "labels.csv")
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: r["timestamp"])
    X, T = [], []
    for r in rows:
        feats = fourier.clip_to_features(r["path"])
        X.append(feats)
        T.append([config.normalize_label(float(r["valence"])),
                  config.normalize_label(float(r["arousal"]))])
    return np.array(X), np.array(T)


def run_from_data(data_dir=config.CLIPS_DIR, seed=config.SEED, calib_frac=0.4,
                  mode="infer-now"):
    X, T = _load_recorded(data_dir)
    if len(X) < 6:
        raise ValueError(
            f"need at least 6 recorded clips, found {len(X)}. Record more with recorder.py"
        )
    cut = max(3, int(len(X) * calib_frac))
    return _fit_and_replay(X[:cut], T[:cut], X[cut:], T[cut:], seed, mode)


def run_continue(data_dir, model_path, mode="infer-now"):
    """Load a previously-saved person model and KEEP adapting on new clips -- no
    retraining. The loaded frozen backbone is the 'static' comparator; the loaded
    plastic model resumes from its saved H. Requires a model saved with a standardizer."""
    from plastic import PlasticModel
    X, T = _load_recorded(data_dir)
    model = PlasticModel.load(model_path)
    if model.standardizer is None:
        raise ValueError("loaded model has no standardizer; re-save with standardizer=(mu, sd)")
    mu, sd = model.standardizer
    X, T = _apply_mode(X, T, mode)
    Xs = (X - mu) / sd
    static_err, plastic_err = _replay(model.backbone, model, Xs, T)   # backbone = frozen comparator
    summary = metrics.summarize(static_err, plastic_err)
    summary["mode"] = mode
    summary["static_err"] = static_err
    summary["plastic_err"] = plastic_err
    summary["_model"] = model
    summary["_standardizer"] = (mu, sd)
    return summary


def main():
    ap = argparse.ArgumentParser(description="static vs plastic voice-psychology experiment")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic voice-like data")
    ap.add_argument("--data", metavar="DIR", help="use recorded clips in DIR (e.g. clips/)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", default=config.RESULTS_DIR)
    ap.add_argument("--mode", choices=["infer-now", "forecast-next"],
                    default="infer-now",
                    help="infer-now: predict current mood; forecast-next: predict next clip's mood")
    ap.add_argument("--save-model", metavar="NPZ",
                    help="save the adapted person model (+standardizer) to this .npz")
    ap.add_argument("--load-model", metavar="NPZ",
                    help="load a saved person model and keep adapting on --data clips (no retraining)")
    args = ap.parse_args()

    label = "infer" if args.mode == "infer-now" else "forecast"
    if args.load_model:
        if not args.data:
            ap.error("--load-model requires --data (the new clips to continue on)")
        result = run_continue(args.data, args.load_model, mode=args.mode)
        title = f"Voice psychology: continued from saved model ({label})"
    elif args.data:
        result = run_from_data(args.data, seed=args.seed, mode=args.mode)
        title = f"Voice psychology: plastic vs static (recorded, {label})"
    else:
        result = run_synthetic(seed=args.seed, mode=args.mode)
        title = f"Voice psychology: plastic vs static (synthetic, drifting, {label})"

    if args.save_model:
        p = result["_model"].save(args.save_model, standardizer=result["_standardizer"])
        print(f"saved person model -> {p}")

    png = metrics.plot_learning_curves(
        result["static_err"], result["plastic_err"],
        os.path.join(args.out, f"learning_curve_{label}.png"), title)
    summary = {k: v for k, v in result.items()
               if not k.startswith("_") and k not in ("static_err", "plastic_err")}
    metrics.write_summary(summary, os.path.join(args.out, f"summary_{label}.json"))

    print(f"mode: {args.mode}")
    print(f"static  late MSE: {result['static_late']:.4f}")
    print(f"plastic late MSE: {result['plastic_late']:.4f}")
    print(f"improvement:      {result['improvement'] * 100:.1f}% error removed")
    print(f"plastic beats static: {result['plastic_beats']}")
    print(f"plot -> {png}")


if __name__ == "__main__":
    main()
