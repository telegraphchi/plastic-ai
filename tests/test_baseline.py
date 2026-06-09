"""Tests for the static baseline MLP."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import baseline  # noqa: E402


def synthetic_dataset(n=200, d=config.FEATURE_DIM, seed=0):
    """A learnable mapping: targets are a fixed smooth function of the features."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    W = rng.standard_normal((config.OUTPUT_DIM, d)) * 0.1
    T = np.tanh(X @ W.T)                     # in (-1, 1), like normalized labels
    return X, T


class TestBaseline(unittest.TestCase):
    def test_training_reduces_error(self):
        X, T = synthetic_dataset()
        model = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=config.SEED)
        before = np.mean((model.predict(X) - T) ** 2)
        model.train(X, T, epochs=config.EPOCHS, lr=config.LEARNING_RATE)
        after = np.mean((model.predict(X) - T) ** 2)
        self.assertLess(after, before * 0.5)   # at least halves the error

    def test_predict_single_vector_shape(self):
        model = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=config.SEED)
        y = model.predict(np.zeros(config.FEATURE_DIM))
        self.assertEqual(y.shape, (config.OUTPUT_DIM,))

    def test_weights_frozen_after_predict(self):
        X, T = synthetic_dataset()
        model = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=config.SEED)
        model.train(X, T, epochs=10, lr=config.LEARNING_RATE)
        model.freeze()
        self.assertTrue(model.is_frozen())
        snapshot = model.W1.copy()
        for _ in range(50):
            model.predict(X)
        self.assertTrue(np.array_equal(model.W1, snapshot))

    def test_frozen_model_refuses_training(self):
        model = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=config.SEED)
        model.freeze()
        X, T = synthetic_dataset(n=10)
        with self.assertRaises(RuntimeError):
            model.train(X, T, epochs=1, lr=0.01)

    def test_reproducible_init(self):
        a = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=42)
        b = baseline.StaticModel(input_dim=config.FEATURE_DIM, seed=42)
        self.assertTrue(np.array_equal(a.W1, b.W1))


if __name__ == "__main__":
    unittest.main()
