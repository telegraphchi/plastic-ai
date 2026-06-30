"""Experiment-level persistence: save an adapted model, then continue from it."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import experiment  # noqa: E402
import fourier  # noqa: E402
import recorder  # noqa: E402
import synth  # noqa: E402


def build_dataset(d, n=12, seed=0):
    rng = np.random.default_rng(seed)
    csv = os.path.join(d, "labels.csv")
    V, A, D = synth.mood_trajectory(n, rng, 0.0, 1.0)
    for i, (v, a, dr) in enumerate(zip(V, A, D)):
        wav = os.path.join(d, f"clip_{i:02d}.wav")
        fourier.write_wav(wav, synth.synth_clip(v, a, dr, rng))
        recorder.append_label(csv, wav, f"2026-06-11T10:{i:02d}:00",
                              config.denormalize_label(v), config.denormalize_label(a))
    return d


class TestExperimentPersist(unittest.TestCase):
    def test_run_attaches_model_and_standardizer(self):
        with tempfile.TemporaryDirectory() as d:
            build_dataset(d)
            r = experiment.run_from_data(d)
            self.assertIn("_model", r)
            self.assertIsNotNone(r["_standardizer"])

    def test_save_then_continue_keeps_learning(self):
        with tempfile.TemporaryDirectory() as d:
            build_dataset(d)
            r1 = experiment.run_from_data(d)
            path = r1["_model"].save(os.path.join(d, "user.npz"),
                                     standardizer=r1["_standardizer"])
            h_end_of_run1 = r1["_model"].H.copy()
            # a fresh process would load and continue on new clips:
            r2 = experiment.run_continue(d, path)
            self.assertIn("plastic_late", r2)
            # it resumed from the saved H and adapted further (didn't reset to zero)
            self.assertFalse(np.allclose(r2["_model"].H, 0.0))
            self.assertFalse(np.array_equal(r2["_model"].H, h_end_of_run1))


if __name__ == "__main__":
    unittest.main()
