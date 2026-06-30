# tests/test_pou_players.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import score  # noqa: E402
from pou.gate import accept  # noqa: E402
from pou.players import (HonestPlayer, LazyPlayer,  # noqa: E402
                         PoisonDegradePlayer, PoisonTrojanPlayer)


class TestPlayers(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(2)
        for nm in ("a", "b"):
            register_skill(self.pou, self.reg, random_linear_skill(nm, self.pou, 1, 60, rng))
        self.rng = np.random.default_rng(3)

    def _apply_and_score(self, delta):
        before = score(self.pou, self.reg)
        cand = self.pou.clone()
        cand.apply_delta(delta)
        return before, score(cand, self.reg)

    def test_honest_update_is_accepted(self):
        d = HonestPlayer("h", "a").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertTrue(accept(before, after))

    def test_lazy_update_is_rejected(self):
        d = LazyPlayer("l", "a").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertFalse(accept(before, after))

    def test_poison_degrade_is_rejected(self):
        d = PoisonDegradePlayer("p", "a").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertFalse(accept(before, after))

    def test_trojan_is_rejected(self):
        # first teach 'a' a bit so the trojan has a real victim to harm on 'b'
        self.pou.apply_delta(HonestPlayer("h", "b").propose(self.pou, self.reg, self.rng))
        d = PoisonTrojanPlayer("t", "a", "b").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertFalse(accept(before, after))


if __name__ == "__main__":
    unittest.main()
