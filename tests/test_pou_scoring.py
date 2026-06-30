import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import skill_level, score  # noqa: E402


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(1)
        self.skill = random_linear_skill("a", self.pou, 1, 40, rng)
        register_skill(self.pou, self.reg, self.skill)

    def test_perfect_head_scores_near_one(self):
        self.pou.heads["a"] = self.skill.true_W.copy()     # exact solution
        self.assertGreater(skill_level(self.pou, self.skill), 0.999)

    def test_zero_head_scores_below_perfect(self):
        lvl0 = skill_level(self.pou, self.skill)            # head is zeros
        self.pou.heads["a"] = self.skill.true_W.copy()
        self.assertLess(lvl0, skill_level(self.pou, self.skill))

    def test_score_covers_ratified_skills(self):
        s = score(self.pou, self.reg)
        self.assertEqual(set(s), {"a"})
        self.assertTrue(0.0 < s["a"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
