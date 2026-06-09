"""Tests for the plastic (Hebbian fast-weights) model."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import baseline  # noqa: E402
import plastic  # noqa: E402


def trained_backbone(seed=config.SEED):
    """A frozen backbone trained on a 'population' mapping."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((300, config.FEATURE_DIM))
    W = rng.standard_normal((config.OUTPUT_DIM, config.FEATURE_DIM)) * 0.1
    T = np.tanh(X @ W.T)
    model = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=seed)
    model.train(X, T, epochs=config.EPOCHS, lr=config.LEARNING_RATE)
    return model.freeze()


def personal_stream(backbone, bias, n=300, seed=7):
    """A single person whose true labels are the population output plus a
    systematic personal offset the frozen backbone never learned."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, config.FEATURE_DIM))
    T = backbone.predict(X) + np.asarray(bias)
    return X, T


class TestPlastic(unittest.TestCase):
    def test_plastic_beats_static_on_personal_offset(self):
        backbone = trained_backbone()
        X, T = personal_stream(backbone, bias=[0.4, -0.3])
        model = plastic.PlasticModel(backbone)

        half = len(X) // 2
        static_err, plastic_err = [], []
        for i in range(len(X)):
            static_err.append(np.mean((backbone.predict(X[i]) - T[i]) ** 2))
            pred = model.predict_and_adapt(X[i], T[i])     # pred is BEFORE update
            plastic_err.append(np.mean((pred - T[i]) ** 2))

        static_late = np.mean(static_err[half:])
        plastic_late = np.mean(plastic_err[half:])
        self.assertLess(plastic_late, static_late * 0.5)

    def test_fast_weights_stay_bounded(self):
        backbone = trained_backbone()
        rng = np.random.default_rng(0)
        model = plastic.PlasticModel(backbone)
        for _ in range(5000):
            x = rng.standard_normal(config.FEATURE_DIM)
            t = rng.standard_normal(config.OUTPUT_DIM) * 3.0   # large, noisy targets
            model.predict_and_adapt(x, t)
        self.assertTrue(np.all(np.isfinite(model.H)))
        self.assertLessEqual(np.max(np.abs(model.H)), config.PLASTIC_CLIP + 1e-9)

    def test_predict_and_adapt_returns_pre_update_prediction(self):
        backbone = trained_backbone()
        model = plastic.PlasticModel(backbone)
        x = np.ones(config.FEATURE_DIM) * 0.5
        t = np.array([0.9, -0.9])
        before = model.predict(x).copy()
        returned = model.predict_and_adapt(x, t)
        self.assertTrue(np.allclose(returned, before))
        after = model.predict(x)
        self.assertFalse(np.allclose(after, before))   # H changed -> prediction moved

    def test_reproducible(self):
        backbone = trained_backbone()
        X, T = personal_stream(backbone, bias=[0.2, 0.2])
        a = plastic.PlasticModel(backbone)
        b = plastic.PlasticModel(backbone)
        for i in range(len(X)):
            a.predict_and_adapt(X[i], T[i])
            b.predict_and_adapt(X[i], T[i])
        self.assertTrue(np.array_equal(a.H, b.H))


if __name__ == "__main__":
    unittest.main()
