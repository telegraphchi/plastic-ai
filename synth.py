"""Synthetic voice-like person for clean, mic-free experiments.

We generate short harmonic signals (like a crude vowel) whose acoustics encode a
hidden psychological state:

    arousal   -> fundamental pitch f0 (energized speech is higher / faster)
    valence   -> spectral brightness (relative energy in higher harmonics)

A `drift` term (0 at calibration, growing over the session) shifts the *acoustic
realization* of the same mood -- modelling how a person's voice changes over days
(or a mic/room change). The mood->voice relationship stays, but its acoustic form
drifts, so a model frozen on the calibration session goes stale while a plastic
model can re-track it. Signals are fed through the real Fourier front door, so the
whole pipeline (including the STFT) is exercised end to end.
"""
import numpy as np

import config

CLIP_SECONDS = 0.4
N_HARMONICS = 12


def synth_clip(valence, arousal, drift=0.0, rng=None):
    """Synthesize one voice-like clip for the given mood. Returns float samples."""
    if rng is None:
        rng = np.random.default_rng(0)
    n = int(CLIP_SECONDS * config.SAMPLE_RATE)
    t = np.arange(n) / config.SAMPLE_RATE

    # arousal -> pitch; drift shifts pitch upward over the session.
    f0 = 110.0 + 50.0 * arousal + 60.0 * drift
    # valence -> brightness (high-harmonic emphasis); drift dampens highs.
    brightness = np.clip(0.55 + 0.4 * valence - 0.3 * drift, 0.05, 0.99)

    sig = np.zeros(n)
    for k in range(1, N_HARMONICS + 1):
        freq = k * f0
        if freq >= config.SAMPLE_RATE / 2:
            break
        sig += (brightness ** (k - 1)) * np.sin(2 * np.pi * freq * t)

    sig += 0.02 * rng.standard_normal(n)             # breath noise
    peak = np.max(np.abs(sig)) + config.EPS
    return (0.8 * sig / peak).astype(np.float64)


def mood_trajectory(n, rng, drift_start=0.0, drift_end=0.0):
    """A smooth wandering (valence, arousal) path plus a linear drift schedule.

    Returns (V, A, D): arrays of length n in roughly [-1, 1] for mood, [0,1] drift.
    """
    # Smooth random walk in mood, kept in range with a tanh.
    steps = rng.standard_normal((n, 2)) * 0.15
    walk = np.cumsum(steps, axis=0)
    mood = np.tanh(walk)                              # (n, 2) in (-1, 1)
    drift = np.linspace(drift_start, drift_end, n)
    return mood[:, 0], mood[:, 1], drift
