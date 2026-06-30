# pou/soul.py
"""Personal soul: a private, on-device Hebbian correction on top of a shared
head -- the same fast-weight rule as plastic.py, kept local to one user."""
import numpy as np

import config


class PersonalSoul:
    def __init__(self, pou, skill_name, eta=0.15, decay=0.02, clip=5.0):
        self.pou = pou
        self.skill_name = skill_name
        self.eta, self.decay, self.clip = eta, decay, clip
        self.D = np.zeros_like(pou.heads[skill_name])

    def _h(self, x):
        return self.pou.features(x)[0]                  # (hidden,)

    def predict(self, x):
        h = self._h(x)
        return (self.pou.heads[self.skill_name] + self.D) @ h

    def predict_and_adapt(self, x, t):
        h = self._h(x)
        t = np.asarray(t, dtype=np.float64)
        y = (self.pou.heads[self.skill_name] + self.D) @ h
        error = t - y
        denom = float(h @ h) + config.EPS
        self.D = (1.0 - self.decay) * self.D + self.eta * np.outer(error, h) / denom
        np.clip(self.D, -self.clip, self.clip, out=self.D)
        return y


def soul_benefit(pou, skill, offset_scale, n, rng):
    """A user whose truth = shared truth + a personal offset. Compare shared-only
    error to soul-adapted error over a stream of the user's own clips."""
    user_W = skill.true_W + offset_scale * rng.standard_normal(skill.true_W.shape)
    soul = PersonalSoul(pou, skill.name)
    shared_errs, soul_errs = [], []
    for _ in range(n):
        x = rng.standard_normal(pou.input_dim)
        t = pou.features(x)[0] @ user_W.T
        shared = pou.heads[skill.name] @ pou.features(x)[0]
        y = soul.predict_and_adapt(x, t)
        shared_errs.append(float(np.mean((shared - t) ** 2)))
        soul_errs.append(float(np.mean((y - t) ** 2)))
    return float(np.mean(shared_errs)), float(np.mean(soul_errs))
