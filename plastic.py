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
from baseline import StaticModel, SAVE_VERSION, _ensure_npz


class PlasticModel:
    def __init__(self, backbone, alpha=config.PLASTIC_ALPHA, eta=config.PLASTIC_ETA,
                 decay=config.PLASTIC_DECAY, clip=config.PLASTIC_CLIP):
        self.backbone = backbone
        self.alpha = alpha
        self.eta = eta
        self.decay = decay
        self.clip = clip
        hidden = backbone.W2.shape[1]
        # H = the personal "fast weights". Starts at all-zeros, meaning "I don't
        # know you yet" -> the model behaves exactly like the frozen backbone.
        # Every observation nudges H, so it slowly becomes YOUR personal model.
        self.H = np.zeros((config.OUTPUT_DIM, hidden))
        self.standardizer = None      # optional (mu, sd) for the feature pipeline

    def reset(self):
        """Forget the current person; start fresh from the backbone."""
        self.H = np.zeros_like(self.H)

    def predict(self, x):
        h = self.backbone.hidden(np.asarray(x, dtype=np.float64))   # frozen hidden activation
        # guess = general knowledge (backbone) + personal correction (alpha * H @ h).
        # When H is still zero, the personal part is zero and this equals the backbone.
        return self.backbone.W2 @ h + self.backbone.b2 + self.alpha * (self.H @ h)

    def predict_and_adapt(self, x, t):
        """Predict (using current fast-weights), then adapt to the true label.

        Returns the prediction made BEFORE the Hebbian update.
        """
        x = np.asarray(x, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)         # t = the true label we're about to see
        h = self.backbone.hidden(x)
        y = self.backbone.W2 @ h + self.backbone.b2 + self.alpha * (self.H @ h)   # ① guess

        # --- the Hebbian learning step (this is what the frozen model can't do) ---
        error = t - y                               # ② how wrong was the guess?
        denom = float(h @ h) + config.EPS           # ③ ||h||^2: scales the step so it
                                                    #    stays stable for loud OR quiet input
        # ④ nudge H toward fixing the error: bigger error * stronger activation =
        #    bigger nudge. (1 - decay) gently forgets old learning so we can track
        #    a voice that drifts over time instead of getting stuck in the past.
        self.H = (1.0 - self.decay) * self.H + self.eta * np.outer(error, h) / denom
        np.clip(self.H, -self.clip, self.clip, out=self.H)   # ⑤ safety: keep H bounded
        return y                                    # ⑥ return the guess made BEFORE learning

    # --- serialization: a person's saved model = backbone + H (+ standardizer) ---
    def save(self, path, standardizer=None):
        """Save the full plastic model to .npz. The backbone is general knowledge;
        H is THIS person's learned personalization. Pass standardizer=(mu, sd) to
        bundle the feature-pipeline stats so the file is self-contained."""
        path = _ensure_npz(path)
        std = standardizer if standardizer is not None else self.standardizer
        arrays = dict(kind="plastic", version=SAVE_VERSION,
                      W1=self.backbone.W1, b1=self.backbone.b1,
                      W2=self.backbone.W2, b2=self.backbone.b2,
                      H=self.H, alpha=self.alpha, eta=self.eta,
                      decay=self.decay, clip=self.clip, has_std=(std is not None))
        if std is not None:
            arrays["mu"] = np.asarray(std[0], dtype=np.float64)
            arrays["sd"] = np.asarray(std[1], dtype=np.float64)
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path):
        d = np.load(_ensure_npz(path), allow_pickle=False)
        bb = StaticModel.__new__(StaticModel)        # reconstruct frozen backbone
        bb.W1, bb.b1, bb.W2, bb.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        bb._frozen = True
        m = cls(bb, alpha=float(d["alpha"]), eta=float(d["eta"]),
                decay=float(d["decay"]), clip=float(d["clip"]))
        m.H = d["H"]                                  # restore the personalization
        m.standardizer = (d["mu"], d["sd"]) if bool(d["has_std"]) else None
        return m
