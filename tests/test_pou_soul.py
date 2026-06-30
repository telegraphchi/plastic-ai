# tests/test_pou_soul.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.players import train_head  # noqa: E402
from pou.soul import PersonalSoul, soul_benefit  # noqa: E402


class TestSoul(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(8)
        self.skill = random_linear_skill("a", self.pou, 1, 80, rng)
        register_skill(self.pou, self.reg, self.skill)
        # bring the shared head close to the average truth first
        self.pou.apply_delta({"a": train_head(self.pou, "a", self.skill.trial_X,
                                               self.skill.trial_T, steps=300, lr=0.5)})

    def test_soul_D_starts_zero_and_adapts(self):
        soul = PersonalSoul(self.pou, "a")
        self.assertTrue(np.allclose(soul.D, 0.0))
        soul.predict_and_adapt(np.ones(8), np.array([0.5]))
        self.assertFalse(np.allclose(soul.D, 0.0))

    def test_soul_beats_shared_only_on_user_data(self):
        shared_err, soul_err = soul_benefit(self.pou, self.skill,
                                            offset_scale=0.5, n=200,
                                            rng=np.random.default_rng(9))
        self.assertLess(soul_err, shared_err)


if __name__ == "__main__":
    unittest.main()
