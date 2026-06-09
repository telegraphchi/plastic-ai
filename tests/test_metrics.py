"""Tests for metrics helpers."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metrics  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_rolling_mean_smooths(self):
        out = metrics.rolling_mean([1.0, 1.0, 1.0, 1.0], window=2)
        self.assertEqual(len(out), 4)
        self.assertTrue(np.allclose(out, 1.0))

    def test_rolling_mean_tracks_trend(self):
        out = metrics.rolling_mean([0.0, 0.0, 10.0, 10.0], window=2)
        self.assertLess(out[0], out[-1])

    def test_summarize_detects_improvement(self):
        static_err = [1.0] * 20
        plastic_err = [1.0] * 10 + [0.25] * 10     # plastic improves in the late window
        s = metrics.summarize(static_err, plastic_err, late_frac=0.5)
        self.assertAlmostEqual(s["static_late"], 1.0, places=6)
        self.assertAlmostEqual(s["plastic_late"], 0.25, places=6)
        self.assertTrue(s["plastic_beats"])
        self.assertGreater(s["improvement"], 0.7)


if __name__ == "__main__":
    unittest.main()
