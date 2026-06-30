"""Multi-ability model: 'many small teams' sharing one perception.

This extends the single-head PlasticModel toward how a brain is organised:

    one SHARED trunk            many LOCALIZED heads, each with its OWN fast memory
    (W1,b1 -> hidden h)         (a slice of the backbone output + its own H)

        x ──► relu(W1 x + b1) = h ──┬──► mood   = W2[mood]·h + b2  + alpha·(H_mood   · h)
              (the "shared center")  ├──► stress = W2[str ]·h + b2  + alpha·(H_stress · h)
                                     └──► ...    each head reads the SAME h

Why this is brain-like:
  * shared perception  -- every ability sees the same hidden representation h.
  * functional localization -- each ability lives in its OWN head with its OWN
    fast-weight memory H; teaching one ability never disturbs another's memory.
  * independent plasticity -- a head only adapts when its ability is observed, so
    different abilities can learn at different times and rates (like the brain).

The slow trunk (W1,b1) and the slow heads (rows of W2) are trained once and frozen
-- general knowledge shared by everyone. Each H is the per-person, per-ability fast
memory, learned online with the same local Hebbian rule as plastic.py.
"""
import numpy as np

import config
from baseline import StaticModel, SAVE_VERSION, _ensure_npz


class MultiAbilityModel:
    def __init__(self, backbone, abilities, alpha=config.PLASTIC_ALPHA,
                 eta=config.PLASTIC_ETA, decay=config.PLASTIC_DECAY,
                 clip=config.PLASTIC_CLIP):
        """backbone : a trained+frozen StaticModel whose output_dim covers ALL heads.
        abilities  : ordered list of (name, output_indices), e.g.
                     [("mood", [0, 1]), ("stress", [2])]."""
        self.backbone = backbone
        self.alpha, self.eta, self.decay, self.clip = alpha, eta, decay, clip
        hidden = backbone.W1.shape[0]
        # one entry per ability: which backbone outputs it owns + its own fast memory.
        self.abilities = {}
        for name, idx in abilities:
            idx = np.asarray(idx, dtype=np.int64)
            self.abilities[name] = {"idx": idx,
                                    "H": np.zeros((len(idx), hidden))}
        self.standardizer = None

    # --- shared perception ---
    def hidden(self, x):
        """The one hidden representation every ability reads."""
        return self.backbone.hidden(np.asarray(x, dtype=np.float64))

    def ability_memory(self, name):
        """The fast-weight memory H for one ability (its personalization)."""
        return self.abilities[name]["H"]

    def _head(self, name, h):
        a = self.abilities[name]
        idx = a["idx"]
        base = self.backbone.W2[idx] @ h + self.backbone.b2[idx]   # frozen general head
        return base + self.alpha * (a["H"] @ h)                     # + personal correction

    # --- inference ---
    def predict(self, x, ability=None):
        """Predict one ability (ability=name) or all of them (-> dict name->vector)."""
        h = self.backbone.hidden(np.asarray(x, dtype=np.float64))
        if ability is not None:
            return self._head(ability, h)
        return {name: self._head(name, h) for name in self.abilities}

    def predict_and_adapt(self, x, labels):
        """Predict every ability, then Hebbian-adapt ONLY the abilities present in
        `labels` (a dict name->target). Unlabeled abilities are left untouched --
        this is the localization: each head learns on its own, when taught.
        Returns the predictions made BEFORE the update."""
        x = np.asarray(x, dtype=np.float64)
        h = self.backbone.hidden(x)
        denom = float(h @ h) + config.EPS          # NLMS scaling: stable for loud/quiet input
        out = {}
        for name, a in self.abilities.items():
            y = self._head(name, h)
            out[name] = y
            if name in labels:                      # only the taught ability adapts
                t = np.asarray(labels[name], dtype=np.float64)
                error = t - y
                a["H"] = (1.0 - self.decay) * a["H"] + self.eta * np.outer(error, h) / denom
                np.clip(a["H"], -self.clip, self.clip, out=a["H"])
        return out

    # --- serialization: backbone + every head's fast memory (+ standardizer) ---
    def save(self, path, standardizer=None):
        path = _ensure_npz(path)
        std = standardizer if standardizer is not None else self.standardizer
        names = list(self.abilities.keys())
        arrays = dict(kind="multi", version=SAVE_VERSION,
                      W1=self.backbone.W1, b1=self.backbone.b1,
                      W2=self.backbone.W2, b2=self.backbone.b2,
                      alpha=self.alpha, eta=self.eta, decay=self.decay, clip=self.clip,
                      names=np.array(names), has_std=(std is not None))
        for i, name in enumerate(names):
            arrays[f"idx_{i}"] = self.abilities[name]["idx"]
            arrays[f"H_{i}"] = self.abilities[name]["H"]
        if std is not None:
            arrays["mu"] = np.asarray(std[0], dtype=np.float64)
            arrays["sd"] = np.asarray(std[1], dtype=np.float64)
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path):
        d = np.load(_ensure_npz(path), allow_pickle=False)
        bb = StaticModel.__new__(StaticModel)
        bb.W1, bb.b1, bb.W2, bb.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        bb._frozen = True
        names = [str(n) for n in d["names"]]
        abilities = [(name, d[f"idx_{i}"]) for i, name in enumerate(names)]
        m = cls(bb, abilities, alpha=float(d["alpha"]), eta=float(d["eta"]),
                decay=float(d["decay"]), clip=float(d["clip"]))
        for i, name in enumerate(names):
            m.abilities[name]["H"] = d[f"H_{i}"]
        m.standardizer = (d["mu"], d["sd"]) if bool(d["has_std"]) else None
        return m
