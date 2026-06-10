"""Tests for the Fourier front door."""
import os
import sys
import wave
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import fourier  # noqa: E402


def make_tone(freq, seconds=1.0, sr=config.SAMPLE_RATE, amp=0.5):
    """A pure sine tone as float32 samples in [-1, 1]."""
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class TestFourier(unittest.TestCase):
    def test_pure_tone_energy_lands_in_correct_band(self):
        # A 1 kHz tone's energy should peak in the band whose range covers 1 kHz.
        freq = 1000.0
        bands = fourier.log_band_energies(make_tone(freq))   # (n_frames, n_bands)
        avg = bands.mean(axis=0)
        peak = int(np.argmax(avg))
        lo, hi = fourier.band_edges(peak)
        self.assertLessEqual(lo, freq)
        self.assertGreaterEqual(hi, freq)

    def test_different_tones_peak_in_different_bands(self):
        low = fourier.log_band_energies(make_tone(200.0)).mean(axis=0)
        high = fourier.log_band_energies(make_tone(4000.0)).mean(axis=0)
        self.assertLess(int(np.argmax(low)), int(np.argmax(high)))

    def test_feature_vector_has_expected_dim(self):
        feats = fourier.samples_to_features(make_tone(440.0))
        self.assertEqual(feats.shape, (config.FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_write_then_read_wav_roundtrips(self):
        path = os.path.join(config.RESULTS_DIR, "_test_roundtrip.wav")
        original = make_tone(440.0)
        fourier.write_wav(path, original)
        try:
            back = fourier.read_wav(path)
            self.assertEqual(len(back), len(original))
            # 16-bit quantization loses a little precision, but should be close.
            self.assertLess(np.max(np.abs(back - original)), 1e-3)
        finally:
            os.remove(path)

    def test_clip_to_features_reads_wav(self):
        # Write a real 16-bit WAV, then extract features from the path.
        path = os.path.join(config.RESULTS_DIR, "_test_tone.wav")
        samples = make_tone(440.0)
        pcm = (samples * 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(config.SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        try:
            feats = fourier.clip_to_features(path)
            self.assertEqual(feats.shape, (config.FEATURE_DIM,))
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
