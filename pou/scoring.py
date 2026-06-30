"""Proof-of-learning: grade the Pou on each skill's held-out trial set."""
import numpy as np


def skill_level(pou, skill):
    pred = pou.predict(skill.trial_X, skill.name)
    mse = float(np.mean((pred - skill.trial_T) ** 2))
    return 1.0 / (1.0 + mse)


def score(pou, registry):
    return {name: skill_level(pou, s) for name, s in registry.ratified().items()}
