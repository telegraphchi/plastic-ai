# tests/test_pou_model.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402


class TestPou(unittest.TestCase):
    def test_heads_start_at_zero_and_predict_zero(self):
        p = Pou(input_dim=8, hidden=16, skill_dims={"a": 2}, seed=0)
        self.assertEqual(p.heads["a"].shape, (2, 16))
        self.assertTrue(np.allclose(p.heads["a"], 0.0))
        y = p.predict(np.ones(8), "a")
        self.assertEqual(y.shape, (1, 2))
        self.assertTrue(np.allclose(y, 0.0))

    def test_features_shape_batch_and_single(self):
        p = Pou(input_dim=8, hidden=16, seed=0)
        self.assertEqual(p.features(np.ones(8)).shape, (1, 16))
        self.assertEqual(p.features(np.ones((5, 8))).shape, (5, 16))

    def test_add_head_and_apply_delta(self):
        p = Pou(input_dim=8, hidden=16, seed=0)
        p.add_head("b", 1)
        d = {"b": np.ones((1, 16))}
        p.apply_delta(d)
        self.assertTrue(np.allclose(p.heads["b"], 1.0))

    def test_clone_is_independent_but_shares_trunk(self):
        p = Pou(input_dim=8, hidden=16, skill_dims={"a": 2}, seed=0)
        c = p.clone()
        c.apply_delta({"a": np.ones((2, 16))})
        self.assertTrue(np.allclose(p.heads["a"], 0.0))   # original untouched
        self.assertIs(c.trunk, p.trunk)                    # frozen trunk shared


if __name__ == "__main__":
    unittest.main()
