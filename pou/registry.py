"""The Skill Registry: the evolving 'exam' the Pou is graded on."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Skill:
    name: str
    out_dim: int
    true_W: np.ndarray        # ground-truth head (out_dim, hidden); NOT given to players
    trial_X: np.ndarray       # held-out exam inputs (m, input_dim)
    trial_T: np.ndarray       # held-out exam targets (m, out_dim)
    ratified: bool = False


class SkillRegistry:
    def __init__(self):
        self.skills = {}
        self.version = 0

    def add_skill(self, skill):
        self.skills[skill.name] = skill
        self.version += 1

    def ratify(self, name):
        self.skills[name].ratified = True
        self.version += 1

    def ratified(self):
        return {n: s for n, s in self.skills.items() if s.ratified}


def random_linear_skill(name, pou, out_dim, n_trial, rng, scale=1.0):
    """A skill whose true target is a fixed linear map of the trunk features --
    perfectly learnable by a linear head, so 'better' is unambiguous."""
    true_W = rng.standard_normal((out_dim, pou.hidden)) * scale
    trial_X = rng.standard_normal((n_trial, pou.input_dim))
    trial_T = pou.features(trial_X) @ true_W.T
    return Skill(name, out_dim, true_W, trial_X, trial_T)


def register_skill(pou, registry, skill):
    """Wire a skill into both the Pou (a head) and the registry (ratified)."""
    pou.add_head(skill.name, skill.out_dim)
    registry.add_skill(skill)
    registry.ratify(skill.name)
