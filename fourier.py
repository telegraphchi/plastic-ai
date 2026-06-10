"""Fourier front door: voice audio -> spectral feature vector.

Pipeline:  wav -> float samples -> Hann-windowed STFT (np.fft.rfft)
           -> log energy in log-spaced frequency bands -> mean+std per band.

Pure NumPy + stdlib `wave`. No heavy audio dependencies.
"""
import os
import wave

import numpy as np

import config

# A "frame" is one short slice of audio we analyse at a time (25 ms here).
# We slide along by "hop" (10 ms), so frames overlap -- this catches sounds
# that fall on a boundary. Lengths are in *samples*: ms * samples-per-second.
_FRAME_LEN = int(round(config.SAMPLE_RATE * config.FRAME_MS / 1000.0))   # e.g. 400 samples
_HOP_LEN = int(round(config.SAMPLE_RATE * config.HOP_MS / 1000.0))       # e.g. 160 samples

# We don't keep every single FFT frequency -- we group them into N_BANDS
# bands. Bands are spaced on a LOG scale (like human hearing: we tell 100 vs
# 200 Hz apart easily, but 5000 vs 5100 Hz barely). N bands need N+1 edges.
_EDGES = np.logspace(
    np.log10(config.FMIN), np.log10(config.FMAX), config.N_BANDS + 1
)
# The exact frequency (Hz) that each FFT output bin corresponds to.
_FREQS = np.fft.rfftfreq(_FRAME_LEN, d=1.0 / config.SAMPLE_RATE)
# For each band, precompute a True/False mask of which FFT bins belong to it,
# so we can sum them quickly later instead of re-checking every time.
_BAND_MASKS = [
    (_FREQS >= _EDGES[i]) & (_FREQS < _EDGES[i + 1]) for i in range(config.N_BANDS)
]
# Hann window: a bell shape that fades each frame in/out at its edges. Without
# it, the hard cut at a frame's start/end would add fake high frequencies.
_HANN = np.hanning(_FRAME_LEN).astype(np.float64)


def band_edges(i):
    """(low_hz, high_hz) frequency range covered by band `i`."""
    return float(_EDGES[i]), float(_EDGES[i + 1])


def _read_wav_with_sr(path):
    """Read a WAV -> (mono float samples in [-1, 1], sample_rate)."""
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        raw = w.readframes(n)           # raw bytes
        chans = w.getnchannels()
        sr = w.getframerate()
    # WAV stores audio as whole numbers from -32768..32767. Dividing by 32768
    # turns them into convenient decimals between -1 and 1.
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if chans > 1:                      # stereo -> average the channels into mono
        samples = samples.reshape(-1, chans).mean(axis=1)
    return samples, sr


def read_wav(path):
    """Read a mono 16-bit WAV into float32 samples in [-1, 1]."""
    return _read_wav_with_sr(path)[0]


def _resample(samples, sr, target_sr):
    """Linear resample to target_sr. Simple (not anti-aliased) but fine for a PoC."""
    samples = np.asarray(samples, dtype=np.float64)
    if sr == target_sr or len(samples) < 2:
        return samples
    n_out = int(round(len(samples) * target_sr / sr))
    old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(new, old, samples)


def read_audio(path, target_sr=config.SAMPLE_RATE):
    """Read any supported audio file -> mono float samples at target_sr.

    .wav is read with the stdlib (no dependency). Other formats (.ogg, .flac,
    .mp3, ...) are read via the optional `soundfile` package. Whatever the source
    channel count or sample rate, the result is mono at target_sr so the rest of
    the pipeline (STFT, bands) lines up.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        samples, sr = _read_wav_with_sr(path)
    else:
        try:
            import soundfile as sf
        except ImportError as e:
            raise RuntimeError(
                f"reading {ext} files needs the optional 'soundfile' package "
                f"(pip install --user soundfile)") from e
        data, sr = sf.read(path, dtype="float64", always_2d=False)
        samples = data.mean(axis=1) if data.ndim > 1 else data
    return _resample(np.asarray(samples, dtype=np.float64), sr, target_sr)


def write_wav(path, samples, sample_rate=config.SAMPLE_RATE):
    """Write float samples in [-1, 1] to a mono 16-bit WAV (inverse of read_wav)."""
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Map the -1..1 decimals back to whole numbers -32767..32767 that WAV stores.
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)          # mono
        w.setsampwidth(2)          # 2 bytes = 16-bit
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path


def _frame(samples):
    """Split samples into overlapping Hann-windowed frames -> (n_frames, frame_len)."""
    if len(samples) < _FRAME_LEN:       # too short? pad with zeros to one frame
        samples = np.pad(samples, (0, _FRAME_LEN - len(samples)))
    n_frames = 1 + (len(samples) - _FRAME_LEN) // _HOP_LEN
    # `idx` is a table of sample positions: row = which frame, col = position
    # inside it. samples[idx] gathers every frame at once (fast, no Python loop).
    idx = np.arange(_FRAME_LEN)[None, :] + _HOP_LEN * np.arange(n_frames)[:, None]
    return samples[idx] * _HANN         # multiply by the bell shape (fade edges)


def frame_power(samples):
    """Per-frame power spectrum -> (power[n_frames, n_freqs], freqs[n_freqs]).

    rfft = the Fourier transform (time -> frequencies); |.|**2 = how strong each
    frequency is. This is the shared primitive behind both the feature front door
    and voice-activity detection (vad.py).
    """
    frames = _frame(np.asarray(samples, dtype=np.float64))
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2      # (n_frames, n_freqs)
    return power, _FREQS


def log_band_energies(samples):
    """Per-frame log energy in each frequency band -> (n_frames, n_bands)."""
    power, _ = frame_power(samples)
    out = np.empty((power.shape[0], config.N_BANDS))
    for b, mask in enumerate(_BAND_MASKS):               # sum power within each band
        out[:, b] = power[:, mask].sum(axis=1) if mask.any() else 0.0
    # log() compresses the huge range of loudness into something the net handles
    # well (quiet and loud sounds become comparable, like the ear's dB scale).
    return np.log(out + config.EPS)                      # +EPS so log(0) never happens


def samples_to_features(samples):
    """Aggregate per-frame band energies into a fixed-length clip feature vector.

    Feature = [mean over frames per band, std over frames per band] -> 2*N_BANDS dims.
    """
    # A clip has many frames, but the net needs ONE fixed-size vector. So per
    # band we keep the mean (typical loudness) and std (how much it varies over
    # the clip -- steady vs wobbly voice). That summary IS the clip's features.
    bands = log_band_energies(samples)
    return np.concatenate([bands.mean(axis=0), bands.std(axis=0)])


def clip_to_features(path):
    """Read an audio file (WAV, or OGG/etc. via soundfile) and return its features."""
    return samples_to_features(read_audio(path))
