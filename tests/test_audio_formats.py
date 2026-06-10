"""Tests for multi-format audio loading (WAV via stdlib, OGG via soundfile).

The OGG tests are skipped automatically if soundfile isn't installed, so the
suite still passes on a WAV-only machine.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import fourier  # noqa: E402

try:
    import soundfile as sf
    HAVE_SOUNDFILE = True
except ImportError:
    HAVE_SOUNDFILE = False


def tone(freq, seconds, sr):
    t = np.arange(int(seconds * sr)) / sr
    return 0.4 * np.sin(2 * np.pi * freq * t)


class TestResample(unittest.TestCase):
    def test_resample_to_target_length(self):
        x = tone(300.0, 0.5, 48000)            # 24000 samples @ 48 kHz
        y = fourier._resample(x, 48000, config.SAMPLE_RATE)
        self.assertEqual(len(y), int(round(len(x) * config.SAMPLE_RATE / 48000)))

    def test_resample_noop_when_rates_match(self):
        x = tone(300.0, 0.2, config.SAMPLE_RATE)
        y = fourier._resample(x, config.SAMPLE_RATE, config.SAMPLE_RATE)
        self.assertTrue(np.array_equal(x, y))


class TestReadAudioWav(unittest.TestCase):
    def test_read_audio_reads_wav_like_read_wav(self):
        path = os.path.join(config.RESULTS_DIR, "_fmt_test.wav")
        fourier.write_wav(path, tone(440.0, 0.3, config.SAMPLE_RATE))
        try:
            a = fourier.read_wav(path)
            b = fourier.read_audio(path)       # same file, 16 kHz -> no resample
            self.assertEqual(len(a), len(b))
            self.assertLess(np.max(np.abs(a - b)), 1e-6)
        finally:
            os.remove(path)


@unittest.skipUnless(HAVE_SOUNDFILE, "soundfile not installed")
class TestReadAudioOgg(unittest.TestCase):
    def _write_ogg(self, d, freq=300.0, seconds=0.5, sr=48000):
        path = os.path.join(d, "clip.ogg")
        sf.write(path, tone(freq, seconds, sr), sr, format="OGG")
        return path, seconds

    def test_read_audio_decodes_and_resamples_ogg(self):
        with tempfile.TemporaryDirectory() as d:
            path, seconds = self._write_ogg(d)
            y = fourier.read_audio(path)       # -> mono float at config.SAMPLE_RATE
            expected = seconds * config.SAMPLE_RATE
            self.assertAlmostEqual(len(y), expected, delta=0.05 * expected)
            self.assertTrue(np.all(np.isfinite(y)))

    def test_clip_to_features_works_on_ogg(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self._write_ogg(d)
            feats = fourier.clip_to_features(path)
            self.assertEqual(feats.shape, (config.FEATURE_DIM,))


@unittest.skipUnless(HAVE_SOUNDFILE, "soundfile not installed")
class TestOggExperiment(unittest.TestCase):
    """The real use case: run the experiment on a folder of .ogg recordings."""

    def test_run_from_data_on_ogg_files(self):
        import experiment
        import recorder
        import synth
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "labels.csv")
            rng = np.random.default_rng(0)
            V, A, D = synth.mood_trajectory(12, rng, 0.0, 1.0)
            for i, (v, a, dr) in enumerate(zip(V, A, D)):
                ogg = os.path.join(d, f"clip_{i:02d}.ogg")
                # save at 44.1 kHz to exercise resampling on load
                sf.write(ogg, synth.synth_clip(v, a, dr, rng), 44100, format="OGG")
                recorder.append_label(csv_path, ogg, f"2026-06-10T10:{i:02d}:00",
                                      config.denormalize_label(v),
                                      config.denormalize_label(a))
            result = experiment.run_from_data(d)
            self.assertIn("plastic_late", result)


if __name__ == "__main__":
    unittest.main()
