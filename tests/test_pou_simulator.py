# tests/test_pou_simulator.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import score  # noqa: E402
from pou.players import HonestPlayer, LazyPlayer, PoisonDegradePlayer  # noqa: E402
from pou.simulator import run  # noqa: E402


class TestSimulator(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(4)
        for nm in ("a", "b"):
            register_skill(self.pou, self.reg, random_linear_skill(nm, self.pou, 1, 80, rng))

    def test_levels_rise_and_no_regression(self):
        players = [HonestPlayer("h1", "a"), HonestPlayer("h2", "b"),
                   LazyPlayer("l1", "a"), PoisonDegradePlayer("p1", "b")]
        start = score(self.pou, self.reg)
        hist = run(self.pou, self.reg, players, rounds=15,
                   rng=np.random.default_rng(5))
        end = {k: v[-1] for k, v in hist["levels"].items()}
        for k in start:
            self.assertGreater(end[k], start[k])              # both skills improved
        # monotonic non-regression within each skill's recorded curve
        for k, curve in hist["levels"].items():
            for i in range(1, len(curve)):
                self.assertGreaterEqual(curve[i], curve[i - 1] - 1e-9)

    def test_points_concentrate_on_honest(self):
        players = [HonestPlayer("h1", "a"), LazyPlayer("l1", "a"),
                   PoisonDegradePlayer("p1", "a")]
        hist = run(self.pou, self.reg, players, rounds=10,
                   rng=np.random.default_rng(6))
        self.assertGreater(hist["points"]["h1"], 0.0)
        self.assertEqual(hist["points"].get("l1", 0.0), 0.0)
        self.assertEqual(hist["points"].get("p1", 0.0), 0.0)

    def test_gate_rejects_all_bad_proposals(self):
        players = [HonestPlayer("h1", "a"), LazyPlayer("l1", "a"),
                   PoisonDegradePlayer("p1", "a")]
        hist = run(self.pou, self.reg, players, rounds=8,
                   rng=np.random.default_rng(7))
        bad = [acc for (_, kind, acc) in hist["decisions"] if kind in ("lazy", "poison")]
        self.assertTrue(len(bad) > 0)
        self.assertFalse(any(bad))                            # never accepted a bad update


if __name__ == "__main__":
    unittest.main()
