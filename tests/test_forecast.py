"""Tests for forecast-next mode (predict the NEXT clip's mood)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import experiment  # noqa: E402


class TestApplyMode(unittest.TestCase):
    def test_infer_now_is_identity(self):
        X = np.arange(10).reshape(5, 2).astype(float)
        T = np.arange(10).reshape(5, 2).astype(float)
        Xo, To = experiment._apply_mode(X, T, "infer-now")
        self.assertTrue(np.array_equal(Xo, X))
        self.assertTrue(np.array_equal(To, T))

    def test_forecast_next_shifts_targets(self):
        X = np.arange(10).reshape(5, 2).astype(float)
        T = np.arange(100, 110).reshape(5, 2).astype(float)
        Xo, To = experiment._apply_mode(X, T, "forecast-next")
        self.assertEqual(len(Xo), 4)
        self.assertEqual(len(To), 4)
        self.assertTrue(np.array_equal(Xo, X[:-1]))   # features for clips 0..3
        self.assertTrue(np.array_equal(To, T[1:]))    # paired with labels of clips 1..4


class TestForecastExperiment(unittest.TestCase):
    def test_forecast_next_runs_and_beats_static(self):
        result = experiment.run_synthetic(seed=config.SEED, mode="forecast-next")
        self.assertTrue(result["plastic_beats"])
        self.assertEqual(result["mode"], "forecast-next")

    def test_forecast_stream_is_one_shorter(self):
        infer = experiment.run_synthetic(seed=config.SEED, mode="infer-now")
        fcast = experiment.run_synthetic(seed=config.SEED, mode="forecast-next")
        self.assertEqual(fcast["n"], infer["n"] - 1)


if __name__ == "__main__":
    unittest.main()
