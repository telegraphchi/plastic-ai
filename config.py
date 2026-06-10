"""Shared constants for the plastic voice-psychology PoC.

Everything tunable in one place so experiments stay reproducible.
"""

# --- Audio / Fourier front-door ---
SAMPLE_RATE = 16_000          # Hz, mono. arecord records at this rate.
FRAME_MS = 25                 # STFT window length in milliseconds
HOP_MS = 10                   # STFT hop length in milliseconds
N_BANDS = 26                  # number of log-spaced frequency bands
FMIN = 50.0                   # lowest band edge (Hz) — below typical voice
FMAX = SAMPLE_RATE / 2        # Nyquist
EPS = 1e-8                    # log floor

# Feature vector = mean + std per band over all frames in a clip.
FEATURE_DIM = 2 * N_BANDS

# --- Models ---
HIDDEN_SIZE = 32              # backbone hidden units
OUTPUT_DIM = 2               # (valence, arousal)

# Baseline training (numpy SGD)
LEARNING_RATE = 0.05
EPOCHS = 400

# --- Plasticity (Approach A: Hebbian fast-weights) ---
PLASTIC_ALPHA = 1.0          # plasticity coefficient (scalar in CORE)
PLASTIC_ETA = 0.15           # Hebbian learning rate
PLASTIC_DECAY = 0.02         # lambda: fast-weight decay toward zero each step
PLASTIC_CLIP = 5.0           # clip |H| entries for stability

# --- Voice activity detection (vad.py) ---
# Speech energy concentrates in the voice band (~85..3500 Hz). A frame is "voiced"
# if that fraction of its energy is high. This is independent of loudness, dynamic
# range, and pitch -- which is what makes it robust across speakers (see vad.py).
VOICE_FMIN = 85.0            # 85 Hz floor also rejects 50/60 Hz mains hum
VOICE_FMAX = 3500.0
VAD_VOICE_RATIO_MIN = 0.60   # frame is voiced if >= this share of energy is in-band
VAD_MIN_VOICE_FRAC = 0.15    # clip "has voice" if >= this fraction of frames are voiced
                            # (real speech: 0.37-0.75; silence/noise/tones: 0.0)

# --- Labels ---
LABEL_MIN = 1.0              # valence/arousal recorded on a 1..5 scale
LABEL_MAX = 5.0

# --- Reproducibility ---
SEED = 1234

# --- Paths ---
CLIPS_DIR = "clips"
RESULTS_DIR = "results"
LABELS_CSV = "clips/labels.csv"


def normalize_label(x: float) -> float:
    """Map a 1..5 rating to [-1, 1] for the network targets."""
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return (x - mid) / half


def denormalize_label(y: float) -> float:
    """Inverse of normalize_label, back to the 1..5 scale."""
    mid = (LABEL_MAX + LABEL_MIN) / 2.0
    half = (LABEL_MAX - LABEL_MIN) / 2.0
    return y * half + mid
