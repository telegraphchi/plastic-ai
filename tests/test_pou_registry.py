import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import (SkillRegistry, random_linear_skill,  # noqa: E402
                          register_skill)


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.rng = np.random.default_rng(0)

    def test_random_linear_skill_trial_matches_truth(self):
        s = random_linear_skill("a", self.pou, out_dim=2, n_trial=20, rng=self.rng)
        self.assertEqual(s.true_W.shape, (2, 16))
        self.assertEqual(s.trial_X.shape, (20, 8))
        # trial targets are exactly features @ true_W.T (a perfectly learnable map)
        expected = self.pou.features(s.trial_X) @ s.true_W.T
        self.assertTrue(np.allclose(s.trial_T, expected))

    def test_add_ratify_version_and_ratified_filter(self):
        reg = SkillRegistry()
        s = random_linear_skill("a", self.pou, 1, 10, self.rng)
        reg.add_skill(s)
        self.assertEqual(reg.ratified(), {})       # not ratified yet
        v = reg.version
        reg.ratify("a")
        self.assertGreater(reg.version, v)
        self.assertIn("a", reg.ratified())

    def test_register_skill_adds_head(self):
        reg = SkillRegistry()
        s = random_linear_skill("b", self.pou, 1, 10, self.rng)
        register_skill(self.pou, reg, s)
        self.assertIn("b", self.pou.heads)
        self.assertIn("b", reg.ratified())


if __name__ == "__main__":
    unittest.main()
