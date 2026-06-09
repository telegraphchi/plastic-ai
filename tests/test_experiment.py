"""Integration test: the headline claim on synthetic voice-like data."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import experiment  # noqa: E402
import synth  # noqa: E402


class TestSynth(unittest.TestCase):
    def test_clip_has_expected_length_and_is_finite(self):
        import numpy as np
        samples = synth.synth_clip(valence=0.2, arousal=-0.4, drift=0.0)
        self.assertEqual(len(samples), int(synth.CLIP_SECONDS * config.SAMPLE_RATE))
        self.assertTrue(np.all(np.isfinite(samples)))


class TestExperiment(unittest.TestCase):
    def test_plastic_beats_static_on_synthetic_voice(self):
        result = experiment.run_synthetic(seed=config.SEED)
        self.assertLess(result["plastic_late"], result["static_late"])
        self.assertTrue(result["plastic_beats"])

    def test_reproducible(self):
        a = experiment.run_synthetic(seed=config.SEED)
        b = experiment.run_synthetic(seed=config.SEED)
        self.assertAlmostEqual(a["plastic_late"], b["plastic_late"], places=10)


if __name__ == "__main__":
    unittest.main()
