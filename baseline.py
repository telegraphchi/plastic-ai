"""Static baseline model: a small numpy MLP, trained once then frozen.

Architecture: input -> Linear -> ReLU(hidden) -> Linear -> (valence, arousal).
This is the "ordinary" network the plastic model must beat: after `freeze()`
its weights never change, so it can only ever model the average, not the
individual. `plastic.py` reuses a trained instance as its frozen backbone.
"""
import numpy as np

import config

SAVE_VERSION = 1


def _ensure_npz(path):
    return path if path.endswith(".npz") else path + ".npz"


def _as_batch(X):
    """Return (X_2d, was_1d) so we can accept a single vector or a batch."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        return X[None, :], True
    return X, False


class StaticModel:
    def __init__(self, input_dim, hidden=config.HIDDEN_SIZE,
                 output_dim=config.OUTPUT_DIM, seed=config.SEED):
        rng = np.random.default_rng(seed)   # seeded -> same "random" start every run
        # Weights start as small random numbers (if all zero, every neuron would
        # learn the same thing). The sqrt(2/in) scale keeps signals from growing
        # or shrinking too much through the ReLU layer (a known good rule of thumb).
        self.W1 = rng.standard_normal((hidden, input_dim)) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden)           # biases: a per-neuron offset, start at 0
        self.W2 = rng.standard_normal((output_dim, hidden)) * 0.1
        self.b2 = np.zeros(output_dim)
        self._frozen = False                 # once True, weights can never change

    # --- inference ---
    def hidden(self, X):
        """ReLU hidden activation. Exposed so the plastic model can reuse it."""
        Xb, was_1d = _as_batch(X)
        H = np.maximum(0.0, Xb @ self.W1.T + self.b1)
        return H[0] if was_1d else H

    def predict(self, X):
        Xb, was_1d = _as_batch(X)
        # Layer 1: mix inputs with W1, add bias, then ReLU = max(0, .) keeps only
        # positive parts (this is what lets the net learn non-straight-line shapes).
        H = np.maximum(0.0, Xb @ self.W1.T + self.b1)
        # Layer 2: mix the hidden values into the 2 outputs (valence, arousal).
        Y = H @ self.W2.T + self.b2
        return Y[0] if was_1d else Y         # unwrap back to a single vector if given one

    # --- training ---
    def train(self, X, T, epochs=config.EPOCHS, lr=config.LEARNING_RATE):
        """Full-batch gradient descent on mean-squared error."""
        if self._frozen:
            raise RuntimeError("model is frozen; cannot train")
        X = np.asarray(X, dtype=np.float64)
        T = np.asarray(T, dtype=np.float64)          # T = the correct answers (targets)
        n = X.shape[0]
        for _ in range(epochs):          # one epoch = one pass over all training clips
            # --- FORWARD: make a guess, remembering each step (Z1, A1) ---
            Z1 = X @ self.W1.T + self.b1             # layer-1 raw values
            A1 = np.maximum(0.0, Z1)                 # after ReLU
            Y = A1 @ self.W2.T + self.b2             # final guess

            # --- BACKWARD (backprop): how should each weight change to shrink
            # the error? We push the error backward through the layers using the
            # chain rule. Each `d...` is "how much the loss blames this thing".
            dY = (2.0 / n) * (Y - T)                 # blame on the output = guess - truth
            dW2 = dY.T @ A1                           # ...turned into a tweak for W2
            db2 = dY.sum(axis=0)
            dA1 = dY @ self.W2                        # blame passed back to the hidden layer
            dZ1 = dA1 * (Z1 > 0)                      # ReLU only passes blame where it was active
            dW1 = dZ1.T @ X                           # ...turned into a tweak for W1
            db1 = dZ1.sum(axis=0)

            # --- UPDATE: step every weight a little bit DOWNHILL (opposite the
            # blame), by amount `lr`. Repeat many times -> error keeps dropping.
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1
        return self

    # --- freezing ---
    def freeze(self):
        self._frozen = True
        return self

    def is_frozen(self):
        return self._frozen

    # --- serialization ---
    def save(self, path):
        """Save the backbone weights to a compact .npz (safe to reload untrusted)."""
        path = _ensure_npz(path)
        np.savez_compressed(path, kind="static", version=SAVE_VERSION,
                            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                            frozen=self._frozen)
        return path

    @classmethod
    def load(cls, path):
        d = np.load(_ensure_npz(path), allow_pickle=False)
        m = cls.__new__(cls)             # bypass __init__ so we don't re-randomize
        m.W1, m.b1, m.W2, m.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        m._frozen = bool(d["frozen"])
        return m
