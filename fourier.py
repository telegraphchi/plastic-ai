"""Fourier front door: voice audio -> spectral feature vector.

Pipeline:  wav -> float samples -> Hann-windowed STFT (np.fft.rfft)
           -> log energy in log-spaced frequency bands -> mean+std per band.

Pure NumPy + stdlib `wave`. No heavy audio dependencies.
"""
import wave

import numpy as np

import config

_FRAME_LEN = int(round(config.SAMPLE_RATE * config.FRAME_MS / 1000.0))
_HOP_LEN = int(round(config.SAMPLE_RATE * config.HOP_MS / 1000.0))

# Log-spaced band edges: N_BANDS bands need N_BANDS+1 edges.
_EDGES = np.logspace(
    np.log10(config.FMIN), np.log10(config.FMAX), config.N_BANDS + 1
)
# FFT bin centre frequencies for one frame.
_FREQS = np.fft.rfftfreq(_FRAME_LEN, d=1.0 / config.SAMPLE_RATE)
# Precompute which FFT bins fall into each band: list of boolean masks.
_BAND_MASKS = [
    (_FREQS >= _EDGES[i]) & (_FREQS < _EDGES[i + 1]) for i in range(config.N_BANDS)
]
_HANN = np.hanning(_FRAME_LEN).astype(np.float64)


def band_edges(i):
    """(low_hz, high_hz) frequency range covered by band `i`."""
    return float(_EDGES[i]), float(_EDGES[i + 1])


def read_wav(path):
    """Read a mono 16-bit WAV into float32 samples in [-1, 1]."""
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        raw = w.readframes(n)
        chans = w.getnchannels()
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if chans > 1:                      # average to mono if needed
        samples = samples.reshape(-1, chans).mean(axis=1)
    return samples


def _frame(samples):
    """Split samples into overlapping Hann-windowed frames -> (n_frames, frame_len)."""
    if len(samples) < _FRAME_LEN:
        samples = np.pad(samples, (0, _FRAME_LEN - len(samples)))
    n_frames = 1 + (len(samples) - _FRAME_LEN) // _HOP_LEN
    idx = np.arange(_FRAME_LEN)[None, :] + _HOP_LEN * np.arange(n_frames)[:, None]
    return samples[idx] * _HANN


def log_band_energies(samples):
    """Per-frame log energy in each frequency band -> (n_frames, n_bands)."""
    frames = _frame(np.asarray(samples, dtype=np.float64))
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2      # (n_frames, n_freqs)
    out = np.empty((frames.shape[0], config.N_BANDS))
    for b, mask in enumerate(_BAND_MASKS):
        out[:, b] = power[:, mask].sum(axis=1) if mask.any() else 0.0
    return np.log(out + config.EPS)


def samples_to_features(samples):
    """Aggregate per-frame band energies into a fixed-length clip feature vector.

    Feature = [mean over frames per band, std over frames per band] -> 2*N_BANDS dims.
    """
    bands = log_band_energies(samples)
    return np.concatenate([bands.mean(axis=0), bands.std(axis=0)])


def clip_to_features(path):
    """Read a WAV file and return its feature vector."""
    return samples_to_features(read_wav(path))
