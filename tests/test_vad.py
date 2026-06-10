"""Tests for voice activity detection (vad.py)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import synth  # noqa: E402
import vad  # noqa: E402


def tone(freq, seconds=0.4, amp=0.5):
    t = np.arange(int(seconds * config.SAMPLE_RATE)) / config.SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float64)


class TestVad(unittest.TestCase):
    def test_detects_voice_in_a_synthetic_voice_clip(self):
        clip = synth.synth_clip(valence=0.2, arousal=0.3, drift=0.0)
        self.assertTrue(vad.clip_has_voice(clip))

    def test_silence_is_not_voice(self):
        silence = np.zeros(int(0.4 * config.SAMPLE_RATE))
        self.assertFalse(vad.clip_has_voice(silence))

    def test_out_of_band_tone_is_not_voice(self):
        # A loud 6 kHz whistle: lots of energy, but outside the voice band.
        self.assertFalse(vad.clip_has_voice(tone(6000.0)))

    def test_voice_score_higher_for_voice_than_silence(self):
        voice = synth.synth_clip(0.0, 0.0, 0.0)
        silence = np.zeros(int(0.4 * config.SAMPLE_RATE))
        self.assertGreater(vad.voice_score(voice), vad.voice_score(silence))

    def test_clip_with_some_voice_is_detected(self):
        silence = np.zeros(int(0.4 * config.SAMPLE_RATE))
        voice = synth.synth_clip(0.1, 0.1, 0.0)
        self.assertTrue(vad.clip_has_voice(np.concatenate([silence, voice])))

    def test_detects_voice_with_wide_dynamic_range(self):
        # Real speech mixes quiet and loud passages. The old peak-anchored VAD
        # excluded the quiet (but still voiced) frames and falsely reported no
        # voice. Voice is voice regardless of how loud the loudest syllable is.
        quiet = 0.06 * synth.synth_clip(0.0, 0.0, 0.0)
        loud = 0.9 * synth.synth_clip(0.2, 0.3, 0.0)
        clip = np.concatenate([quiet, quiet, quiet, loud])   # mostly quiet voiced
        self.assertTrue(vad.clip_has_voice(clip))

    def test_pitch_does_not_bias_detection(self):
        # Deep (male-like) and high (female-like) voices must both be detected --
        # detection must not depend on pitch. (Real male recordings score 0.70+;
        # we use f0~100 Hz here to avoid a pure-tone FFT-bin-edge artifact at the
        # 85 Hz floor that only affects near-sinusoidal synthetic clips.)
        low = synth.synth_clip(valence=0.0, arousal=-0.2)   # deep voice (f0 ~100 Hz)
        high = synth.synth_clip(valence=0.0, arousal=0.9)   # high voice
        self.assertTrue(vad.clip_has_voice(low))
        self.assertTrue(vad.clip_has_voice(high))

    def test_rejects_broadband_noise(self):
        noise = 0.1 * np.random.default_rng(0).standard_normal(int(0.5 * config.SAMPLE_RATE))
        self.assertFalse(vad.clip_has_voice(noise))


if __name__ == "__main__":
    unittest.main()
