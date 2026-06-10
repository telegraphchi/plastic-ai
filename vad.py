"""Voice Activity Detection: does an audio clip contain speech?

Used by recorder.py to skip silent / noisy clips so the training data stays clean.

A frame counts as "voice" when most of its energy sits in the human voice band
(~85..3500 Hz): VAD_VOICE_RATIO_MIN of frame energy must be in-band. This single
test is what separates speech (energy concentrated in the voice band) from silence
(~0 ratio), broadband noise (~0.43 -- energy spread everywhere), low hums and
high whistles (energy outside the band). Crucially the ratio is a *fraction* of
energy, so it is independent of loudness, dynamic range, and pitch -- an earlier
version gated on energy "within N dB of the loudest frame", which silently
rejected real speakers whose recordings had a wide dynamic range (e.g. a loud
syllable over quieter passages). See git history / tests for that regression.

A clip "has voice" if at least VAD_MIN_VOICE_FRAC of its frames are voiced -- which
naturally measures the *fraction of speech* (pauses score ~0 and don't count).

Limitation: this keys on voice-band tonal energy, so a sustained in-band musical
tone (e.g. a flute) would also read as "voice". That is fine for the goal here
(keep clips that contain audible voice-like sound, drop silence/noise). Built on
fourier.frame_power, so it reuses the same STFT as the feature front door.
"""
import numpy as np

import config
import fourier


def voice_band_ratio(samples):
    """Per-frame fraction of energy inside the voice band -> (n_frames,)."""
    power, freqs = fourier.frame_power(samples)          # (n_frames, n_freqs)
    total = power.sum(axis=1)                            # energy per frame
    band = (freqs >= config.VOICE_FMIN) & (freqs <= config.VOICE_FMAX)
    voice = power[:, band].sum(axis=1)                   # energy in the voice band
    return voice / (total + config.EPS)                  # 0 for silence -> rejected


def voice_frame_mask(samples):
    """Boolean per-frame: which frames look like speech (voice-band concentrated)."""
    return voice_band_ratio(samples) > config.VAD_VOICE_RATIO_MIN


def voice_score(samples):
    """Fraction of frames that look like speech (0..1). Handy for thresholds/debug."""
    mask = voice_frame_mask(samples)
    return float(mask.mean()) if mask.size else 0.0


def clip_has_voice(samples, min_voice_frac=config.VAD_MIN_VOICE_FRAC):
    """True if the clip contains enough speech frames to keep."""
    return voice_score(samples) >= min_voice_frac
