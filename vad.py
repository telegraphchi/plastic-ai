"""Voice Activity Detection: does an audio clip contain speech?

Used by recorder.py to skip silent / noisy clips so the training data stays clean.

A frame counts as "voice" when BOTH hold:
  1. it is loud relative to the clip -- its log-power is within VAD_DYN_RANGE of the
     loudest frame (this is level-robust: works for quiet or loud recordings alike);
  2. most of its energy sits in the human voice band (~85..3500 Hz), which rules out
     hums, whistles, and broadband noise that are loud but not speech.

A clip "has voice" if at least VAD_MIN_VOICE_FRAC of its frames qualify. Built on
fourier.frame_power, so it reuses the same STFT as the feature front door.
"""
import numpy as np

import config
import fourier


def _frame_metrics(samples):
    """Return (log_energy[n_frames], voice_band_ratio[n_frames])."""
    power, freqs = fourier.frame_power(samples)          # (n_frames, n_freqs)
    total = power.sum(axis=1)                            # energy per frame
    band = (freqs >= config.VOICE_FMIN) & (freqs <= config.VOICE_FMAX)
    voice = power[:, band].sum(axis=1)                   # energy in the voice band
    ratio = voice / (total + config.EPS)                 # 0 for silence -> rejected
    log_energy = np.log(total + config.EPS)
    return log_energy, ratio


def voice_frame_mask(samples):
    """Boolean per-frame: which frames look like speech."""
    log_energy, ratio = _frame_metrics(samples)
    loud = log_energy > (log_energy.max() - config.VAD_DYN_RANGE)
    in_voice_band = ratio > config.VAD_VOICE_RATIO_MIN
    return loud & in_voice_band


def voice_score(samples):
    """Fraction of frames that look like speech (0..1). Handy for thresholds/debug."""
    mask = voice_frame_mask(samples)
    return float(mask.mean()) if mask.size else 0.0


def clip_has_voice(samples, min_voice_frac=config.VAD_MIN_VOICE_FRAC):
    """True if the clip contains enough speech frames to keep."""
    return voice_score(samples) >= min_voice_frac
