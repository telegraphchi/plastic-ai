"""Time-loops: a frozen recurrent reservoir that gives the model a memory of order.

Everything else in this project is feed-forward: one clip in, one answer out, no
sense of "what came before". The brain is full of loops -- signals feed back, so
it remembers SEQUENCES. This module adds that with the cheapest honest trick:
an Echo State Network (reservoir computing).

    x_t ─►┌───────────────────────────────────┐
          │  state_t = (1-leak)·state_{t-1}    │── state_t ─► (readout) ─► y_t
          │           + leak·tanh(W_in x_t      │      ▲
          │                    + W_res state_{t-1} + b) │ the state is a FADING ECHO
          └───────────────────────────────────┘        of the whole input history

Why this fits the project:
  * The reservoir (W_in, W_res, bias) is RANDOM and FROZEN -- never trained, like
    our backbone. Its only job is to hold a rich, fading memory of the input
    stream. Only a small readout learns.
  * "Echo state property": we scale W_res so its spectral radius < 1, which makes
    the echo fade and the state stay bounded (stable on-device, no blow-up).
  * leak sets the memory timescale (small leak = longer memory).
  * "Huge size" becomes a real knob: more reservoir neurons = more memory capacity.

The readout can be anything. TemporalPlasticModel puts our PlasticModel on top,
so the final model has all three brain pillars at once: frozen knowledge
(reservoir) + plasticity (Hebbian fast-weights) + memory of order (the loop).
"""
import numpy as np

import config


class Reservoir:
    def __init__(self, n_inputs, n_reservoir=200, leak=0.5, spectral_radius=0.9,
                 input_scale=1.0, bias_scale=0.1, seed=config.SEED):
        rng = np.random.default_rng(seed)
        self.n_inputs = n_inputs
        self.n_reservoir = n_reservoir
        self.leak = leak
        # W_in: how each input drives the reservoir (random, frozen).
        self.W_in = rng.uniform(-input_scale, input_scale, (n_reservoir, n_inputs))
        self.bias = rng.uniform(-bias_scale, bias_scale, n_reservoir)
        # W_res: the recurrent loop. Scale it so the largest eigenvalue magnitude
        # equals spectral_radius (<1) -- this is what makes the memory fade and stay
        # stable (the "echo state property").
        W = rng.standard_normal((n_reservoir, n_reservoir))
        radius = np.max(np.abs(np.linalg.eigvals(W)))
        self.W_res = W * (spectral_radius / radius)
        self.reset()

    def reset(self):
        """Forget all history; start the echo from silence."""
        self.state = np.zeros(self.n_reservoir)

    def step(self, x):
        """Advance one time-step and return the (copied) reservoir state.
        The new state mixes a little of the new input with the fading old state."""
        x = np.asarray(x, dtype=np.float64)
        pre = self.W_in @ x + self.W_res @ self.state + self.bias
        self.state = (1.0 - self.leak) * self.state + self.leak * np.tanh(pre)
        return self.state.copy()

    def run(self, X, reset=True):
        """Feed a whole sequence X (T, n_inputs); return states (T, n_reservoir)."""
        if reset:
            self.reset()
        X = np.asarray(X, dtype=np.float64)
        return np.array([self.step(x) for x in X])


# --- linear readout (the standard ESN readout): ridge regression with a bias term ---
def fit_readout(states, targets, reg=1e-6):
    """Least-squares map states -> targets (with a bias column). Returns W (n+1, m)."""
    S = _augment(states)
    Y = np.asarray(targets, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    A = S.T @ S + reg * np.eye(S.shape[1])
    return np.linalg.solve(A, S.T @ Y)


def apply_readout(W, states):
    return _augment(states) @ W


def _augment(states):
    S = np.asarray(states, dtype=np.float64)
    return np.hstack([S, np.ones((len(S), 1))])


class OnlineReadout:
    """Continual (streaming) readout trained by Recursive Least Squares (RLS).

    fit_readout() is BATCH: it needs every sample at once and solves a single
    least-squares problem. OnlineReadout learns the SAME mapping one sample at a
    time -- predict, see the truth, update -- never storing the history. Each
    update is the exact least-squares solution so far, so it converges to what
    batch ridge would give.

        update(state, target):
            k  = P s / (lam + sᵀ P s)        # how much to trust this sample
            W += (target - W s) ⊗ k          # nudge the readout toward the truth
            P  = (P - k (P s)ᵀ) / lam        # shrink the running covariance

    `lam` is a forgetting factor in (0, 1]. lam = 1 remembers all of history (good
    for a fixed world). lam < 1 down-weights old samples, so the readout keeps
    TRACKING when the person/relationship drifts -- continual learning that never
    freezes. Cost per step is O((n+1)^2), trivial on an ordinary device.
    """

    def __init__(self, n_features, n_outputs, lam=1.0, delta=1e-2):
        self.lam = lam
        self.W = np.zeros((n_outputs, n_features + 1))     # +1 column = bias
        self.P = np.eye(n_features + 1) / delta            # running inverse-covariance

    @staticmethod
    def _aug(s):
        return np.append(np.asarray(s, dtype=np.float64), 1.0)

    def predict(self, s):
        return self.W @ self._aug(s)

    def update(self, s, target):
        """Predict from state s, then learn from the true target. Returns the
        prediction made BEFORE the update."""
        s = self._aug(s)
        target = np.atleast_1d(np.asarray(target, dtype=np.float64))
        pred = self.W @ s
        Ps = self.P @ s
        k = Ps / (self.lam + float(s @ Ps))                # RLS gain
        self.W = self.W + np.outer(target - pred, k)
        self.P = (self.P - np.outer(k, Ps)) / self.lam
        return pred


class TemporalPlasticModel:
    """Reservoir (frozen memory of order) + a plastic readout (online Hebbian).
    Stream clips through `observe`; the reservoir carries the history, the readout
    predicts and adapts to the person. Call reset() to start a new sequence."""

    def __init__(self, reservoir, readout):
        self.reservoir = reservoir            # Reservoir
        self.readout = readout                # PlasticModel whose backbone takes state input

    def reset(self):
        self.reservoir.reset()

    def observe(self, x, t):
        """Advance memory with x, predict, then adapt the readout to true label t.
        Returns the prediction made BEFORE adapting."""
        s = self.reservoir.step(x)
        return self.readout.predict_and_adapt(s, t)

    def predict(self, x):
        """Advance memory with x and predict (no adaptation)."""
        s = self.reservoir.step(x)
        return self.readout.predict(s)
