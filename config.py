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
VOICE_FMIN = 85.0            # human voice energy lives roughly in 85..3500 Hz
VOICE_FMAX = 3500.0
VAD_DYN_RANGE = 3.0          # a frame counts as "active" if its log-power is within
                            # this much of the clip's loudest frame (level-robust)
VAD_VOICE_RATIO_MIN = 0.55   # ...AND this fraction of its energy is in the voice band
VAD_MIN_VOICE_FRAC = 0.30    # clip "has voice" if >= this fraction of frames qualify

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
