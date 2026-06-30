import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.gate import gains, accept, total_gain  # noqa: E402


class TestGate(unittest.TestCase):
    def test_accept_genuine_improvement(self):
        self.assertTrue(accept({"a": 0.5, "b": 0.5}, {"a": 0.7, "b": 0.5}))

    def test_reject_no_improvement(self):
        self.assertFalse(accept({"a": 0.5}, {"a": 0.5}))         # lazy/no-op

    def test_reject_regression_even_with_an_improvement(self):
        # improves a, but breaks b -> trojan -> rejected
        self.assertFalse(accept({"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.4}))

    def test_total_gain_counts_only_positive(self):
        g = total_gain({"a": 0.5, "b": 0.5}, {"a": 0.7, "b": 0.5})
        self.assertAlmostEqual(g, 0.2)

    def test_gains_per_skill(self):
        self.assertAlmostEqual(gains({"a": 0.5}, {"a": 0.6})["a"], 0.1)


if __name__ == "__main__":
    unittest.main()
