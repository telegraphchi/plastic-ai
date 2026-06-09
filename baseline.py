"""Static baseline model: a small numpy MLP, trained once then frozen.

Architecture: input -> Linear -> ReLU(hidden) -> Linear -> (valence, arousal).
This is the "ordinary" network the plastic model must beat: after `freeze()`
its weights never change, so it can only ever model the average, not the
individual. `plastic.py` reuses a trained instance as its frozen backbone.
"""
import numpy as np

import config


def _as_batch(X):
    """Return (X_2d, was_1d) so we can accept a single vector or a batch."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        return X[None, :], True
    return X, False


class StaticModel:
    def __init__(self, input_dim, hidden=config.HIDDEN_SIZE,
                 output_dim=config.OUTPUT_DIM, seed=config.SEED):
        rng = np.random.default_rng(seed)
        # He-ish init for the ReLU layer, small init for the output layer.
        self.W1 = rng.standard_normal((hidden, input_dim)) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = rng.standard_normal((output_dim, hidden)) * 0.1
        self.b2 = np.zeros(output_dim)
        self._frozen = False

    # --- inference ---
    def hidden(self, X):
        """ReLU hidden activation. Exposed so the plastic model can reuse it."""
        Xb, was_1d = _as_batch(X)
        H = np.maximum(0.0, Xb @ self.W1.T + self.b1)
        return H[0] if was_1d else H

    def predict(self, X):
        Xb, was_1d = _as_batch(X)
        H = np.maximum(0.0, Xb @ self.W1.T + self.b1)
        Y = H @ self.W2.T + self.b2
        return Y[0] if was_1d else Y

    # --- training ---
    def train(self, X, T, epochs=config.EPOCHS, lr=config.LEARNING_RATE):
        """Full-batch gradient descent on mean-squared error."""
        if self._frozen:
            raise RuntimeError("model is frozen; cannot train")
        X = np.asarray(X, dtype=np.float64)
        T = np.asarray(T, dtype=np.float64)
        n = X.shape[0]
        for _ in range(epochs):
            Z1 = X @ self.W1.T + self.b1
            A1 = np.maximum(0.0, Z1)
            Y = A1 @ self.W2.T + self.b2
            dY = (2.0 / n) * (Y - T)                 # (n, out)
            dW2 = dY.T @ A1                           # (out, hidden)
            db2 = dY.sum(axis=0)
            dA1 = dY @ self.W2                        # (n, hidden)
            dZ1 = dA1 * (Z1 > 0)
            dW1 = dZ1.T @ X                           # (hidden, in)
            db1 = dZ1.sum(axis=0)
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
