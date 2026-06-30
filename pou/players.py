# pou/players.py
"""Players generate candidate weight-deltas. Honest ones improve a skill;
lazy ones do nothing useful; poison ones try to harm the Pou."""
import numpy as np


def sample_local(skill, pou, n, noise, rng):
    X = rng.standard_normal((n, pou.input_dim))
    T = pou.features(X) @ skill.true_W.T + noise * rng.standard_normal((n, skill.out_dim))
    return X, T


def train_head(pou, skill_name, X, T, steps=60, lr=0.5):
    """NLMS-normalized gradient descent on one linear head; return the DELTA from
    the current head. Dividing the step by the mean feature energy keeps it stable
    no matter the trunk's feature scale (the same normalization trick as plastic.py;
    a plain `lr * grad` step diverges because the trunk's Gram eigenvalues are large)."""
    H = pou.features(X)                       # (n, hidden)
    W = pou.heads[skill_name].copy()          # (out, hidden)
    n = len(H)
    denom = float((H ** 2).sum()) / n + 1e-8  # mean feature energy (NLMS denominator)
    for _ in range(steps):
        grad = (2.0 / n) * (H @ W.T - T).T @ H
        W = W - (lr / denom) * grad
    return W - pou.heads[skill_name]


class HonestPlayer:
    kind = "honest"

    def __init__(self, name, skill_name, n=8, noise=0.0, steps=60, lr=0.5):
        self.name = name
        self.skill_name = skill_name
        self.n, self.noise, self.steps, self.lr = n, noise, steps, lr

    def propose(self, pou, registry, rng):
        skill = registry.skills[self.skill_name]
        X, T = sample_local(skill, pou, self.n, self.noise, rng)
        return {self.skill_name: train_head(pou, self.skill_name, X, T, self.steps, self.lr)}


class LazyPlayer:
    kind = "lazy"

    def __init__(self, name, skill_name):
        self.name = name
        self.skill_name = skill_name

    def propose(self, pou, registry, rng):
        # does no real work -> a no-op the gate rejects for "no improvement"
        return {self.skill_name: np.zeros_like(pou.heads[self.skill_name])}


class PoisonDegradePlayer:
    kind = "poison"

    def __init__(self, name, skill_name, steps=60, lr=0.5):
        self.name = name
        self.skill_name = skill_name
        self.steps, self.lr = steps, lr

    def propose(self, pou, registry, rng):
        skill = registry.skills[self.skill_name]
        X, T = sample_local(skill, pou, 8, 0.0, rng)
        return {self.skill_name: train_head(pou, self.skill_name, X, -T, self.steps, self.lr)}


class PoisonTrojanPlayer:
    kind = "poison"

    def __init__(self, name, good_skill, victim_skill, steps=60, lr=0.5):
        self.name = name
        self.good_skill = good_skill
        self.victim_skill = victim_skill
        self.steps, self.lr = steps, lr

    def propose(self, pou, registry, rng):
        good = registry.skills[self.good_skill]
        victim = registry.skills[self.victim_skill]
        Xg, Tg = sample_local(good, pou, 8, 0.0, rng)
        Xv, Tv = sample_local(victim, pou, 8, 0.0, rng)
        return {
            self.good_skill: train_head(pou, self.good_skill, Xg, Tg, self.steps, self.lr),
            self.victim_skill: train_head(pou, self.victim_skill, Xv, -Tv, self.steps, self.lr),
        }
