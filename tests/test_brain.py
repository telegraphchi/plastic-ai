"""Multi-ability ('many small teams') model: one shared trunk, localized heads,
each head with its OWN fast memory H.

The brain-faithful properties we assert:
  * shared perception   -> all abilities read the SAME hidden representation
  * localization        -> teaching ability A does NOT change ability B's memory
  * independent memory  -> each head's H personalizes on its own
  * graceful default     -> an un-taught ability still answers (from the backbone)
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from baseline import StaticModel  # noqa: E402
from brain import MultiAbilityModel  # noqa: E402


def make_backbone(total_out, seed=0):
    """A frozen trunk whose output layer covers ALL abilities (jointly trained)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((80, config.FEATURE_DIM))
    T = rng.standard_normal((80, total_out)) * 0.3
    bb = StaticModel(input_dim=config.FEATURE_DIM, output_dim=total_out, seed=seed)
    bb.train(X, T)
    bb.freeze()
    return bb


class TestMultiAbility(unittest.TestCase):
    def setUp(self):
        self.bb = make_backbone(3)
        # ability "mood" owns backbone outputs 0,1 ; "stress" owns output 2.
        self.model = MultiAbilityModel(
            self.bb, abilities=[("mood", [0, 1]), ("stress", [2])])
        self.x = np.random.default_rng(1).standard_normal(config.FEATURE_DIM)

    def test_shared_trunk_is_one_hidden_layer(self):
        h = self.model.hidden(self.x)
        self.assertEqual(h.shape, (config.HIDDEN_SIZE,))

    def test_predict_answers_every_ability(self):
        out = self.model.predict(self.x)
        self.assertEqual(set(out), {"mood", "stress"})
        self.assertEqual(out["mood"].shape, (2,))
        self.assertEqual(out["stress"].shape, (1,))

    def test_localization_teaching_one_leaves_others_untouched(self):
        stress_before = self.model.ability_memory("stress").copy()
        # label ONLY mood
        self.model.predict_and_adapt(self.x, {"mood": [0.5, -0.2]})
        stress_after = self.model.ability_memory("stress")
        self.assertTrue(np.array_equal(stress_before, stress_after),
                        "teaching 'mood' must not change 'stress' fast memory")
        self.assertFalse(np.allclose(self.model.ability_memory("mood"), 0.0),
                         "'mood' fast memory should have changed")

    def test_untaught_ability_falls_back_to_backbone(self):
        # with H still zero, the head equals the backbone's own output for that slice
        h = self.bb.hidden(self.x)
        expected = self.bb.W2[2] @ h + self.bb.b2[2]
        got = self.model.predict(self.x, ability="stress")
        self.assertTrue(np.allclose(got, expected))

    def test_each_head_learns_its_own_offset(self):
        # present a fixed clip with a fixed target; the head's fast memory should
        # drive its error down for EACH ability independently.
        target = {"mood": np.array([0.6, -0.4]), "stress": np.array([0.9])}
        e0 = {k: None for k in target}
        for step in range(60):
            out = self.model.predict_and_adapt(self.x, target)
            if step == 0:
                for k in target:
                    e0[k] = float(np.mean((out[k] - target[k]) ** 2))
        final = self.model.predict(self.x)
        for k in target:
            ef = float(np.mean((final[k] - target[k]) ** 2))
            self.assertLess(ef, e0[k], f"{k} head did not reduce its error")

    def test_save_load_roundtrip_preserves_each_memory(self):
        self.model.predict_and_adapt(self.x, {"mood": [0.3, 0.1], "stress": [0.7]})
        with tempfile.TemporaryDirectory() as d:
            path = self.model.save(os.path.join(d, "brain.npz"))
            loaded = MultiAbilityModel.load(path)
        for name in ("mood", "stress"):
            self.assertTrue(np.array_equal(
                self.model.ability_memory(name), loaded.ability_memory(name)))
        # and it predicts identically
        a = self.model.predict(self.x)
        b = loaded.predict(self.x)
        for name in a:
            self.assertTrue(np.allclose(a[name], b[name]))


if __name__ == "__main__":
    unittest.main()
