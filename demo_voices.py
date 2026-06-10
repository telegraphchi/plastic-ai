"""Save synthetic voices as .wav files so you can actually LISTEN to them.

The synthetic experiment normally generates voices only in memory. This script
writes a handful of clips at clearly different moods to results/demo_voices/, so
you can hear what "calm" vs "energized" sounds like to the model, plus a pair
showing the same mood before/after voice "drift".

Run:   python3 demo_voices.py
Then play the .wav files in any audio player.
"""
import os

import numpy as np

import config
import fourier
import synth

# (filename, description, valence, arousal, drift)
_DEMOS = [
    ("calm_lowenergy",       "calm + low energy (relaxed/sleepy)",   -0.9, -0.9, 0.0),
    ("calm_highenergy",      "calm + high energy (relaxed/alert)",   -0.9,  0.9, 0.0),
    ("stressed_lowenergy",   "stressed + low energy (tense/tired)",   0.9, -0.9, 0.0),
    ("stressed_highenergy",  "stressed + high energy (tense/wired)",  0.9,  0.9, 0.0),
    ("neutral",              "neutral mood",                          0.0,  0.0, 0.0),
    ("neutral_drifted",      "same neutral mood AFTER voice drift",   0.0,  0.0, 1.0),
]

REPEAT = 4   # tile the 0.4s clip a few times so it's long enough to hear comfortably


def make_demo_clips(out_dir):
    """Write the demo clips into out_dir. Returns a list of (path, description)."""
    rng = np.random.default_rng(config.SEED)
    written = []
    for name, desc, valence, arousal, drift in _DEMOS:
        clip = synth.synth_clip(valence, arousal, drift, rng)
        clip = np.tile(clip, REPEAT)                 # make it longer / easier to hear
        path = os.path.join(out_dir, f"{name}.wav")
        fourier.write_wav(path, clip)
        written.append((path, desc))
    return written


def main():
    out_dir = os.path.join(config.RESULTS_DIR, "demo_voices")
    clips = make_demo_clips(out_dir)
    print(f"Wrote {len(clips)} demo voices to {out_dir}/ -- play them in any audio player:\n")
    for path, desc in clips:
        print(f"  {os.path.basename(path):24s}  {desc}")
    print("\nTip: compare 'neutral' vs 'neutral_drifted' to hear the drift the")
    print("plastic model learns to track, and 'calm_*' vs 'stressed_*' for mood.")


if __name__ == "__main__":
    main()
