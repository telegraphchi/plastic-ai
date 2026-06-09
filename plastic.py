"""Plastic model (Approach A): frozen backbone + Hebbian fast-weights.

The backbone (a trained, frozen StaticModel) supplies general "average person"
knowledge. On top of its output layer we add a fast-weight matrix `H` that keeps
adapting to ONE person, on-device, after every observation -- no backprop.

Prediction:
    h = relu(W1 x + b1)                         # frozen backbone hidden activation
    y = W2 h + b2 + alpha * (H h)               # backbone + personal fast-weights

Update after seeing the true label t (local, error-modulated Hebbian):
    H <- clip( (1 - decay) * H + eta * outer(t - y, h) / (||h||^2 + eps) )

The update is "Hebbian" -- it correlates the post-layer error signal (t - y)
with the pre-layer activation h -- but normalized by ||h||^2 so it stays stable
on-device regardless of feature scale (NLMS-style). `decay` leaks old personal
weight away (so it can track drift) and `clip` bounds every entry.
Cost per observation is O(output_dim * hidden) -- trivial on an ordinary device.
"""
import numpy as np

import config


class PlasticModel:
    def __init__(self, backbone, alpha=config.PLASTIC_ALPHA, eta=config.PLASTIC_ETA,
                 decay=config.PLASTIC_DECAY, clip=config.PLASTIC_CLIP):
        self.backbone = backbone
        self.alpha = alpha
        self.eta = eta
        self.decay = decay
        self.clip = clip
        hidden = backbone.W2.shape[1]
        self.H = np.zeros((config.OUTPUT_DIM, hidden))

    def reset(self):
        """Forget the current person; start fresh from the backbone."""
        self.H = np.zeros_like(self.H)

    def predict(self, x):
        h = self.backbone.hidden(np.asarray(x, dtype=np.float64))
        return self.backbone.W2 @ h + self.backbone.b2 + self.alpha * (self.H @ h)

    def predict_and_adapt(self, x, t):
        """Predict (using current fast-weights), then adapt to the true label.

        Returns the prediction made BEFORE the Hebbian update.
        """
        x = np.asarray(x, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        h = self.backbone.hidden(x)
        y = self.backbone.W2 @ h + self.backbone.b2 + self.alpha * (self.H @ h)

        error = t - y
        denom = float(h @ h) + config.EPS
        self.H = (1.0 - self.decay) * self.H + self.eta * np.outer(error, h) / denom
        np.clip(self.H, -self.clip, self.clip, out=self.H)
        return y
