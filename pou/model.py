"""The shared Pou: a frozen random trunk + one linear head per skill."""
import numpy as np

from baseline import StaticModel


class Pou:
    def __init__(self, input_dim, hidden, skill_dims=None, seed=0):
        self.input_dim = input_dim
        self.hidden = hidden
        # frozen random trunk; we only ever use its hidden() projection.
        self.trunk = StaticModel(input_dim=input_dim, hidden=hidden,
                                 output_dim=1, seed=seed).freeze()
        self.heads = {}
        for name, out_dim in (skill_dims or {}).items():
            self.add_head(name, out_dim)

    def add_head(self, name, out_dim):
        self.heads[name] = np.zeros((out_dim, self.hidden))

    def features(self, X):
        return self.trunk.hidden(np.atleast_2d(np.asarray(X, dtype=np.float64)))

    def predict(self, X, skill):
        return self.features(X) @ self.heads[skill].T

    def clone(self):
        new = Pou.__new__(Pou)
        new.input_dim = self.input_dim
        new.hidden = self.hidden
        new.trunk = self.trunk                       # frozen -> safe to share
        new.heads = {k: v.copy() for k, v in self.heads.items()}
        return new

    def apply_delta(self, delta):
        for name, d in delta.items():
            self.heads[name] = self.heads[name] + d
