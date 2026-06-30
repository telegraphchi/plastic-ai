"""Time-loops: a frozen recurrent reservoir gives the model a MEMORY OF ORDER.

A plain feed-forward net sees one clip and has no idea what came before. A
reservoir keeps a hidden state that is a fading echo of the whole input history,
so a tiny linear readout can recover things that depend on the PAST (e.g. "what
was the input one step ago", "is the value rising").

We assert the defining property of an Echo State Network:
  * stability  -- spectral radius of the recurrent matrix is scaled as requested,
                  and the state stays bounded (the echo fades, never explodes).
  * memory     -- from the state you CAN predict a delayed input; from the current
                  input alone you CANNOT (it carries no info about the past).
  * determinism / reset.
And that a plastic readout on top of the reservoir still adapts online.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from baseline import StaticModel  # noqa: E402
from plastic import PlasticModel  # noqa: E402
from temporal import (Reservoir, TemporalPlasticModel, OnlineReadout,  # noqa: E402
                      fit_readout, apply_readout)


def _mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


class TestReservoir(unittest.TestCase):
    def test_same_seed_is_deterministic(self):
        a = Reservoir(n_inputs=2, n_reservoir=50, seed=7)
        b = Reservoir(n_inputs=2, n_reservoir=50, seed=7)
        self.assertTrue(np.array_equal(a.W_res, b.W_res))
        self.assertTrue(np.array_equal(a.W_in, b.W_in))

    def test_spectral_radius_is_scaled(self):
        res = Reservoir(n_inputs=1, n_reservoir=80, spectral_radius=0.8, seed=3)
        r = float(np.max(np.abs(np.linalg.eigvals(res.W_res))))
        self.assertAlmostEqual(r, 0.8, delta=0.05)

    def test_state_stays_bounded(self):
        res = Reservoir(n_inputs=2, n_reservoir=100, seed=4)
        X = np.random.default_rng(5).standard_normal((500, 2)) * 5.0
        S = res.run(X)
        self.assertTrue(np.isfinite(S).all())
        self.assertLess(np.abs(S).max(), 1.05)        # leaky tanh state: |s| < 1

    def test_reset_makes_run_reproducible(self):
        res = Reservoir(n_inputs=1, n_reservoir=40, seed=1)
        X = np.random.default_rng(2).standard_normal((50, 1))
        S1 = res.run(X, reset=True)
        S2 = res.run(X, reset=True)
        self.assertTrue(np.allclose(S1, S2))

    def test_memory_of_order_recovers_a_delayed_input(self):
        rng = np.random.default_rng(0)
        u = rng.standard_normal(800)
        X = u[:, None]
        res = Reservoir(n_inputs=1, n_reservoir=120, leak=0.6,
                        spectral_radius=0.9, seed=1)
        S = res.run(X)
        target = u[:-1, None]          # at time t, predict the PREVIOUS input u[t-1]
        S_t, X_t = S[1:], X[1:]        # state / current input at time t
        cut = len(S_t) // 2
        var = float(target[cut:].var())

        Wr = fit_readout(S_t[:cut], target[:cut])
        err_state = _mse(apply_readout(Wr, S_t[cut:]), target[cut:])
        Wn = fit_readout(X_t[:cut], target[:cut])
        err_now = _mse(apply_readout(Wn, X_t[cut:]), target[cut:])

        self.assertLess(err_state, 0.4 * var, "reservoir state should remember u[t-1]")
        self.assertGreater(err_now, 0.6 * var, "current input carries no info about u[t-1]")


class TestTemporalPlastic(unittest.TestCase):
    def _model(self):
        res = Reservoir(n_inputs=config.FEATURE_DIM, n_reservoir=60, seed=0)
        bb = StaticModel(input_dim=60, output_dim=config.OUTPUT_DIM, seed=0).freeze()
        return TemporalPlasticModel(res, PlasticModel(bb))

    def test_streaming_predicts_and_adapts(self):
        m = self._model()
        x = np.random.default_rng(1).standard_normal(config.FEATURE_DIM)
        out = m.observe(x, np.array([0.3, -0.1]))
        self.assertEqual(np.asarray(out).shape, (config.OUTPUT_DIM,))
        self.assertFalse(np.allclose(m.readout.H, 0.0), "plastic readout should adapt")

    def test_memory_carries_across_steps(self):
        m = self._model()
        x = np.ones(config.FEATURE_DIM)
        s1 = m.reservoir.step(x).copy()
        s2 = m.reservoir.step(x).copy()    # same input, but history differs
        self.assertFalse(np.allclose(s1, s2), "state must depend on history, not just x")


class TestOnlineReadout(unittest.TestCase):
    """Continual (streaming) training of the readout, one sample at a time."""

    def test_recovers_linear_map_online(self):
        rng = np.random.default_rng(0)
        n = 6
        W_true = rng.standard_normal((2, n))
        ro = OnlineReadout(n_features=n, n_outputs=2, lam=1.0, delta=1e-2)
        for _ in range(400):
            s = rng.standard_normal(n)
            ro.update(s, W_true @ s)            # learn from each sample as it arrives
        s = rng.standard_normal(n)
        self.assertTrue(np.allclose(ro.predict(s), W_true @ s, atol=1e-3))

    def test_online_error_decreases(self):
        rng = np.random.default_rng(1)
        n = 5
        W_true = rng.standard_normal((1, n))
        ro = OnlineReadout(n_features=n, n_outputs=1)
        errs = []
        for _ in range(300):
            s = rng.standard_normal(n)
            pred = ro.update(s, W_true @ s)     # prediction BEFORE the update
            errs.append(float(np.mean((pred - W_true @ s) ** 2)))
        self.assertLess(np.mean(errs[-50:]), np.mean(errs[:50]))

    def test_forgetting_factor_tracks_a_changed_rule(self):
        rng = np.random.default_rng(2)
        n = 5
        Wa, Wb = rng.standard_normal((1, n)), rng.standard_normal((1, n))
        track = OnlineReadout(n, 1, lam=0.95)   # forgets -> keeps adapting
        infinite = OnlineReadout(n, 1, lam=1.0)  # remembers everything -> gets sluggish
        for _ in range(300):                     # phase 1: rule Wa
            s = rng.standard_normal(n)
            track.update(s, Wa @ s)
            infinite.update(s, Wa @ s)
        et, ef = [], []
        for _ in range(300):                     # phase 2: rule switches to Wb
            s = rng.standard_normal(n)
            y = Wb @ s
            et.append(float(np.mean((track.predict(s) - y) ** 2)))
            ef.append(float(np.mean((infinite.predict(s) - y) ** 2)))
            track.update(s, y)
            infinite.update(s, y)
        self.assertLess(np.mean(et[-50:]), np.mean(ef[-50:]),
                        "forgetting readout should track the new rule better")


if __name__ == "__main__":
    unittest.main()
