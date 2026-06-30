"""Tests for serializing the network to disk (save/load)."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import baseline  # noqa: E402
import plastic  # noqa: E402


def trained_backbone(seed=config.SEED):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((200, config.FEATURE_DIM))
    W = rng.standard_normal((config.OUTPUT_DIM, config.FEATURE_DIM)) * 0.1
    T = np.tanh(X @ W.T)
    m = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=seed)
    m.train(X, T, epochs=50)
    return m.freeze()


class TestPersist(unittest.TestCase):
    def test_static_roundtrip_predictions_identical(self):
        m = trained_backbone()
        X = np.random.default_rng(1).standard_normal((20, config.FEATURE_DIM))
        with tempfile.TemporaryDirectory() as d:
            p = m.save(os.path.join(d, "bb.npz"))
            loaded = baseline.StaticModel.load(p)
        self.assertTrue(np.array_equal(loaded.predict(X), m.predict(X)))
        self.assertTrue(loaded.is_frozen())

    def test_plastic_roundtrip_predictions_identical(self):
        model = plastic.PlasticModel(trained_backbone())
        rng = np.random.default_rng(2)
        for _ in range(30):                       # adapt a bit so H is non-trivial
            model.predict_and_adapt(rng.standard_normal(config.FEATURE_DIM),
                                    rng.standard_normal(config.OUTPUT_DIM))
        X = rng.standard_normal((15, config.FEATURE_DIM))
        with tempfile.TemporaryDirectory() as d:
            p = model.save(os.path.join(d, "person.npz"))
            loaded = plastic.PlasticModel.load(p)
        self.assertTrue(np.array_equal(loaded.H, model.H))
        for x in X:
            self.assertTrue(np.allclose(loaded.predict(x), model.predict(x)))

    def test_reloaded_plastic_resumes_adaptation_bit_for_bit(self):
        # The whole point: a saved model must CONTINUE learning exactly as if it
        # had never been saved -> persistent personalization across sessions.
        live = plastic.PlasticModel(trained_backbone())
        rng = np.random.default_rng(3)
        warmup = [(rng.standard_normal(config.FEATURE_DIM),
                   rng.standard_normal(config.OUTPUT_DIM)) for _ in range(20)]
        future = [(rng.standard_normal(config.FEATURE_DIM),
                   rng.standard_normal(config.OUTPUT_DIM)) for _ in range(20)]
        for x, t in warmup:
            live.predict_and_adapt(x, t)
        with tempfile.TemporaryDirectory() as d:
            reloaded = plastic.PlasticModel.load(live.save(os.path.join(d, "p.npz")))
        for x, t in future:                       # same future stream through both
            a = live.predict_and_adapt(x, t)
            b = reloaded.predict_and_adapt(x, t)
            self.assertTrue(np.allclose(a, b))
        self.assertTrue(np.array_equal(live.H, reloaded.H))

    def test_standardizer_travels_with_the_model(self):
        model = plastic.PlasticModel(trained_backbone())
        mu = np.arange(config.FEATURE_DIM, dtype=float)
        sd = np.ones(config.FEATURE_DIM) * 2.0
        with tempfile.TemporaryDirectory() as d:
            p = model.save(os.path.join(d, "p.npz"), standardizer=(mu, sd))
            loaded = plastic.PlasticModel.load(p)
        self.assertIsNotNone(loaded.standardizer)
        self.assertTrue(np.array_equal(loaded.standardizer[0], mu))
        self.assertTrue(np.array_equal(loaded.standardizer[1], sd))


if __name__ == "__main__":
    unittest.main()
