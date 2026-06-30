# Pou Phase 1 (Simulation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A NumPy-only simulation that proves the Pou mechanism — a crowd collectively trains one shared, multi-skill creature, a do-no-harm gate rejects poison and forgetting, points concentrate on honest contributors, and an optional private "personal soul" beats shared-only on a user's own data.

**Architecture:** A `pou/` package in this repo. The shared **Pou** is a frozen random trunk (reusing `baseline.StaticModel`'s hidden layer) plus one linear **head** per skill. A **SkillRegistry** holds each skill's ground-truth head and a held-out trial set. **scoring** measures each skill's level (proof-of-learning); the **gate** accepts an update only if it improves ≥1 skill and regresses none beyond ε. **players** produce candidate weight-deltas (honest / lazy / poison). The **simulator** runs rounds, gating each update sequentially against the current Pou. A **PersonalSoul** (the `plastic.py` Hebbian rule applied to a head) demonstrates private personalization.

**Tech Stack:** Python 3.12, NumPy, stdlib `unittest`. Reuses `baseline.py` (trunk) and the Hebbian rule from `plastic.py` (soul). No network, no blockchain, no new dependencies.

## Global Constraints

- NumPy-only; no new third-party dependencies. (matches the repo)
- Run Python as `python3` (this machine has no `python`).
- Tests use stdlib `unittest`; place them under `tests/` and prepend the repo root to `sys.path` exactly like existing tests (`sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`).
- Imports of repo modules are bare (`from baseline import StaticModel`), resolved via the repo root on `sys.path` — same convention as `plastic.py`.
- TDD: write the failing test first, watch it fail, implement minimally, watch it pass, commit. One deliverable per task.
- Skill level metric: `level = 1.0 / (1.0 + mse)` ∈ (0, 1]; higher is better.
- Gate tolerance default `eps = 1e-4`.
- A *delta* is always a `dict` mapping skill-name → `ndarray` of shape `(out_dim, hidden)`.

---

### Task 1: The shared Pou model

**Files:**
- Create: `pou/__init__.py`
- Create: `pou/model.py`
- Test: `tests/test_pou_model.py`

**Interfaces:**
- Consumes: `baseline.StaticModel` (`__init__(input_dim, hidden, output_dim, seed)`, `.freeze()`, `.hidden(X)` → `(n, hidden)` for 2-D `X`).
- Produces:
  - `Pou(input_dim, hidden, skill_dims=None, seed=0)` — `skill_dims`: `dict[str, int]`.
  - `Pou.add_head(name, out_dim)` — adds a zeros head `(out_dim, hidden)`.
  - `Pou.features(X)` → `(n, hidden)` (accepts 1-D or 2-D `X`).
  - `Pou.predict(X, skill)` → `(n, out_dim)`.
  - `Pou.clone()` → deep-copied heads, shared frozen trunk.
  - `Pou.apply_delta(delta)` — `delta`: `dict[str, ndarray(out_dim, hidden)]`.
  - attributes: `.input_dim`, `.hidden`, `.heads` (`dict[str, ndarray]`), `.trunk`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_model.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402


class TestPou(unittest.TestCase):
    def test_heads_start_at_zero_and_predict_zero(self):
        p = Pou(input_dim=8, hidden=16, skill_dims={"a": 2}, seed=0)
        self.assertEqual(p.heads["a"].shape, (2, 16))
        self.assertTrue(np.allclose(p.heads["a"], 0.0))
        y = p.predict(np.ones(8), "a")
        self.assertEqual(y.shape, (1, 2))
        self.assertTrue(np.allclose(y, 0.0))

    def test_features_shape_batch_and_single(self):
        p = Pou(input_dim=8, hidden=16, seed=0)
        self.assertEqual(p.features(np.ones(8)).shape, (1, 16))
        self.assertEqual(p.features(np.ones((5, 8))).shape, (5, 16))

    def test_add_head_and_apply_delta(self):
        p = Pou(input_dim=8, hidden=16, seed=0)
        p.add_head("b", 1)
        d = {"b": np.ones((1, 16))}
        p.apply_delta(d)
        self.assertTrue(np.allclose(p.heads["b"], 1.0))

    def test_clone_is_independent_but_shares_trunk(self):
        p = Pou(input_dim=8, hidden=16, skill_dims={"a": 2}, seed=0)
        c = p.clone()
        c.apply_delta({"a": np.ones((2, 16))})
        self.assertTrue(np.allclose(p.heads["a"], 0.0))   # original untouched
        self.assertIs(c.trunk, p.trunk)                    # frozen trunk shared


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_model -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou'`.

- [ ] **Step 3: Write minimal implementation**

```python
# pou/__init__.py
```

```python
# pou/model.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_model -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/__init__.py pou/model.py tests/test_pou_model.py
git commit -m "pou: shared Pou model (frozen trunk + per-skill linear heads)"
```

---

### Task 2: Skill registry with ground-truth skills

**Files:**
- Create: `pou/registry.py`
- Test: `tests/test_pou_registry.py`

**Interfaces:**
- Consumes: `Pou.features`, `Pou.add_head`, `Pou.hidden`, `Pou.input_dim`.
- Produces:
  - `Skill` dataclass: `name:str`, `out_dim:int`, `true_W:ndarray(out_dim,hidden)`, `trial_X:ndarray(m,input_dim)`, `trial_T:ndarray(m,out_dim)`, `ratified:bool=False`.
  - `SkillRegistry()` with `.skills` (`dict`), `.version` (`int`), `.add_skill(skill)`, `.ratify(name)`, `.ratified()` → `dict[str, Skill]`.
  - `random_linear_skill(name, pou, out_dim, n_trial, rng, scale=1.0)` → `Skill` (pure; does not mutate `pou`).
  - `register_skill(pou, registry, skill)` — adds the head to `pou`, adds the skill to `registry`, and ratifies it.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_registry.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import (SkillRegistry, random_linear_skill,  # noqa: E402
                          register_skill)


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.rng = np.random.default_rng(0)

    def test_random_linear_skill_trial_matches_truth(self):
        s = random_linear_skill("a", self.pou, out_dim=2, n_trial=20, rng=self.rng)
        self.assertEqual(s.true_W.shape, (2, 16))
        self.assertEqual(s.trial_X.shape, (20, 8))
        # trial targets are exactly features @ true_W.T (a perfectly learnable map)
        expected = self.pou.features(s.trial_X) @ s.true_W.T
        self.assertTrue(np.allclose(s.trial_T, expected))

    def test_add_ratify_version_and_ratified_filter(self):
        reg = SkillRegistry()
        s = random_linear_skill("a", self.pou, 1, 10, self.rng)
        reg.add_skill(s)
        self.assertEqual(reg.ratified(), {})       # not ratified yet
        v = reg.version
        reg.ratify("a")
        self.assertGreater(reg.version, v)
        self.assertIn("a", reg.ratified())

    def test_register_skill_adds_head(self):
        reg = SkillRegistry()
        s = random_linear_skill("b", self.pou, 1, 10, self.rng)
        register_skill(self.pou, reg, s)
        self.assertIn("b", self.pou.heads)
        self.assertIn("b", reg.ratified())


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_registry -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou.registry'`.

- [ ] **Step 3: Write minimal implementation**

```python
# pou/registry.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_registry -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/registry.py tests/test_pou_registry.py
git commit -m "pou: skill registry + ground-truth linear skills"
```

---

### Task 3: Scoring (proof-of-learning)

**Files:**
- Create: `pou/scoring.py`
- Test: `tests/test_pou_scoring.py`

**Interfaces:**
- Consumes: `Pou.predict`, `SkillRegistry.ratified`, `Skill.trial_X`, `Skill.trial_T`, `Skill.name`.
- Produces:
  - `skill_level(pou, skill)` → `float` in (0, 1], `= 1/(1+mse)` on the trial set.
  - `score(pou, registry)` → `dict[str, float]` over ratified skills.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_scoring.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import skill_level, score  # noqa: E402


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(1)
        self.skill = random_linear_skill("a", self.pou, 1, 40, rng)
        register_skill(self.pou, self.reg, self.skill)

    def test_perfect_head_scores_near_one(self):
        self.pou.heads["a"] = self.skill.true_W.copy()     # exact solution
        self.assertGreater(skill_level(self.pou, self.skill), 0.999)

    def test_zero_head_scores_below_perfect(self):
        lvl0 = skill_level(self.pou, self.skill)            # head is zeros
        self.pou.heads["a"] = self.skill.true_W.copy()
        self.assertLess(lvl0, skill_level(self.pou, self.skill))

    def test_score_covers_ratified_skills(self):
        s = score(self.pou, self.reg)
        self.assertEqual(set(s), {"a"})
        self.assertTrue(0.0 < s["a"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_scoring -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou.scoring'`.

- [ ] **Step 3: Write minimal implementation**

```python
# pou/scoring.py
"""Proof-of-learning: grade the Pou on each skill's held-out trial set."""
import numpy as np


def skill_level(pou, skill):
    pred = pou.predict(skill.trial_X, skill.name)
    mse = float(np.mean((pred - skill.trial_T) ** 2))
    return 1.0 / (1.0 + mse)


def score(pou, registry):
    return {name: skill_level(pou, s) for name, s in registry.ratified().items()}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_scoring -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/scoring.py tests/test_pou_scoring.py
git commit -m "pou: proof-of-learning scoring (skill levels)"
```

---

### Task 4: The do-no-harm gate

**Files:**
- Create: `pou/gate.py`
- Test: `tests/test_pou_gate.py`

**Interfaces:**
- Consumes: score dicts (`dict[str, float]`) from Task 3.
- Produces:
  - `gains(before, after)` → `dict[str, float]` (`after - before` per skill).
  - `accept(before, after, eps=1e-4)` → `bool` (improves ≥1 AND regresses none > eps).
  - `total_gain(before, after)` → `float` (sum of positive per-skill gains; the reward measure).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_gate.py
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.gate import gains, accept, total_gain  # noqa: E402


class TestGate(unittest.TestCase):
    def test_accept_genuine_improvement(self):
        self.assertTrue(accept({"a": 0.5, "b": 0.5}, {"a": 0.7, "b": 0.5}))

    def test_reject_no_improvement(self):
        self.assertFalse(accept({"a": 0.5}, {"a": 0.5}))         # lazy/no-op

    def test_reject_regression_even_with_an_improvement(self):
        # improves a, but breaks b -> trojan -> rejected
        self.assertFalse(accept({"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.4}))

    def test_total_gain_counts_only_positive(self):
        g = total_gain({"a": 0.5, "b": 0.5}, {"a": 0.7, "b": 0.5})
        self.assertAlmostEqual(g, 0.2)

    def test_gains_per_skill(self):
        self.assertEqual(gains({"a": 0.5}, {"a": 0.6})["a"], 0.1)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_gate -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou.gate'`.

- [ ] **Step 3: Write minimal implementation**

```python
# pou/gate.py
"""The do-no-harm gate: the Pou's immune system (identity-independent)."""


def gains(before, after):
    return {k: after[k] - before[k] for k in before}


def accept(before, after, eps=1e-4):
    g = gains(before, after)
    improved = any(v > eps for v in g.values())
    regressed = any(v < -eps for v in g.values())
    return improved and not regressed


def total_gain(before, after):
    return sum(max(0.0, after[k] - before[k]) for k in before)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_gate -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/gate.py tests/test_pou_gate.py
git commit -m "pou: do-no-harm gate (accept iff improves >=1, regresses none)"
```

---

### Task 5: Players (honest, lazy, poison)

**Files:**
- Create: `pou/players.py`
- Test: `tests/test_pou_players.py`

**Interfaces:**
- Consumes: `Pou.features`, `Pou.heads`, `Skill.true_W`, `Skill.name`, scoring/gate from Tasks 3–4.
- Produces:
  - `sample_local(skill, pou, n, noise, rng)` → `(X(n,input_dim), T(n,out_dim))` labelled by the skill's truth.
  - `train_head(pou, skill_name, X, T, steps=60, lr=0.5)` → `ndarray(out_dim, hidden)` **delta** (trained head minus current head). NLMS-normalized so it is stable for any feature scale.
  - Player classes, each with `.name` (`str`), `.kind` (`"honest"|"lazy"|"poison"`), and `propose(pou, registry, rng)` → delta dict:
    - `HonestPlayer(name, skill_name, n=8, noise=0.0, steps=60, lr=0.5)`
    - `LazyPlayer(name, skill_name)` — submits a zero delta (no real work).
    - `PoisonDegradePlayer(name, skill_name, steps=60, lr=0.5)` — trains on negated labels.
    - `PoisonTrojanPlayer(name, good_skill, victim_skill, steps=60, lr=0.5)` — improves one, wrecks another.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_players.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import score  # noqa: E402
from pou.gate import accept  # noqa: E402
from pou.players import (HonestPlayer, LazyPlayer,  # noqa: E402
                         PoisonDegradePlayer, PoisonTrojanPlayer)


class TestPlayers(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(2)
        for nm in ("a", "b"):
            register_skill(self.pou, self.reg, random_linear_skill(nm, self.pou, 1, 60, rng))
        self.rng = np.random.default_rng(3)

    def _apply_and_score(self, delta):
        before = score(self.pou, self.reg)
        cand = self.pou.clone()
        cand.apply_delta(delta)
        return before, score(cand, self.reg)

    def test_honest_update_is_accepted(self):
        d = HonestPlayer("h", "a").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertTrue(accept(before, after))

    def test_lazy_update_is_rejected(self):
        d = LazyPlayer("l", "a").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertFalse(accept(before, after))

    def test_poison_degrade_is_rejected(self):
        d = PoisonDegradePlayer("p", "a").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertFalse(accept(before, after))

    def test_trojan_is_rejected(self):
        # first teach 'a' a bit so the trojan has a real victim to harm on 'b'
        self.pou.apply_delta(HonestPlayer("h", "b").propose(self.pou, self.reg, self.rng))
        d = PoisonTrojanPlayer("t", "a", "b").propose(self.pou, self.reg, self.rng)
        before, after = self._apply_and_score(d)
        self.assertFalse(accept(before, after))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_players -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou.players'`.

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_players -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/players.py tests/test_pou_players.py
git commit -m "pou: players (honest, lazy, poison-degrade, poison-trojan)"
```

---

### Task 6: The simulator (gated rounds)

**Files:**
- Create: `pou/simulator.py`
- Test: `tests/test_pou_simulator.py`

**Interfaces:**
- Consumes: `Pou`, `SkillRegistry`, players (Task 5), `score` (Task 3), `accept`/`total_gain` (Task 4).
- Produces:
  - `run(pou, registry, players, rounds, eps=1e-4, rng=None)` → `dict` with keys:
    - `"levels"`: `dict[str, list[float]]` — each skill's level after each round.
    - `"points"`: `dict[str, float]` — cumulative gain credited per player name.
    - `"decisions"`: `list[tuple[str, str, bool]]` — `(player_name, player_kind, accepted)` for every proposal across all rounds.
  - Each round: shuffle players; for each, score current Pou, clone+apply candidate, score, gate vs the *current* Pou (sequential); if accepted, apply for real and credit `total_gain`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_simulator.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import score  # noqa: E402
from pou.players import HonestPlayer, LazyPlayer, PoisonDegradePlayer  # noqa: E402
from pou.simulator import run  # noqa: E402


class TestSimulator(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(4)
        for nm in ("a", "b"):
            register_skill(self.pou, self.reg, random_linear_skill(nm, self.pou, 1, 80, rng))

    def test_levels_rise_and_no_regression(self):
        players = [HonestPlayer("h1", "a"), HonestPlayer("h2", "b"),
                   LazyPlayer("l1", "a"), PoisonDegradePlayer("p1", "b")]
        start = score(self.pou, self.reg)
        hist = run(self.pou, self.reg, players, rounds=15,
                   rng=np.random.default_rng(5))
        end = {k: v[-1] for k, v in hist["levels"].items()}
        for k in start:
            self.assertGreater(end[k], start[k])              # both skills improved
        # monotonic non-regression within each skill's recorded curve
        for k, curve in hist["levels"].items():
            for i in range(1, len(curve)):
                self.assertGreaterEqual(curve[i], curve[i - 1] - 1e-9)

    def test_points_concentrate_on_honest(self):
        players = [HonestPlayer("h1", "a"), LazyPlayer("l1", "a"),
                   PoisonDegradePlayer("p1", "a")]
        hist = run(self.pou, self.reg, players, rounds=10,
                   rng=np.random.default_rng(6))
        self.assertGreater(hist["points"]["h1"], 0.0)
        self.assertEqual(hist["points"].get("l1", 0.0), 0.0)
        self.assertEqual(hist["points"].get("p1", 0.0), 0.0)

    def test_gate_rejects_all_bad_proposals(self):
        players = [HonestPlayer("h1", "a"), LazyPlayer("l1", "a"),
                   PoisonDegradePlayer("p1", "a")]
        hist = run(self.pou, self.reg, players, rounds=8,
                   rng=np.random.default_rng(7))
        bad = [acc for (_, kind, acc) in hist["decisions"] if kind in ("lazy", "poison")]
        self.assertTrue(len(bad) > 0)
        self.assertFalse(any(bad))                            # never accepted a bad update


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_simulator -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou.simulator'`.

- [ ] **Step 3: Write minimal implementation**

```python
# pou/simulator.py
"""Run the Pou game: rounds of players proposing updates, each gated against
the current shared Pou (sequential -> the Pou never regresses)."""
import numpy as np

from pou.scoring import score
from pou.gate import accept, total_gain


def run(pou, registry, players, rounds, eps=1e-4, rng=None):
    rng = rng or np.random.default_rng(0)
    points = {}
    decisions = []
    levels = {name: [] for name in registry.ratified()}

    order = list(players)
    for _ in range(rounds):
        rng.shuffle(order)
        for player in order:
            before = score(pou, registry)
            delta = player.propose(pou, registry, rng)
            cand = pou.clone()
            cand.apply_delta(delta)
            after = score(cand, registry)
            ok = accept(before, after, eps)
            decisions.append((player.name, player.kind, ok))
            if ok:
                pou.apply_delta(delta)
                points[player.name] = points.get(player.name, 0.0) + total_gain(before, after)
        current = score(pou, registry)
        for name in levels:
            levels[name].append(current[name])
    return {"levels": levels, "points": points, "decisions": decisions}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_simulator -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/simulator.py tests/test_pou_simulator.py
git commit -m "pou: simulator (sequential gated rounds, points, decisions)"
```

---

### Task 7: Personal soul (private on-device personalization)

**Files:**
- Create: `pou/soul.py`
- Test: `tests/test_pou_soul.py`

**Interfaces:**
- Consumes: `Pou.features`, `Pou.heads`, `Skill.true_W`, `Skill.out_dim`, `config.EPS`.
- Produces:
  - `PersonalSoul(pou, skill_name, eta=0.15, decay=0.02, clip=5.0)` with `.D` (`ndarray(out_dim, hidden)`), `.predict(x)`, `.predict_and_adapt(x, t)` (returns pre-update prediction; Hebbian/NLMS update of `.D`, the same rule as `plastic.py`).
  - `soul_benefit(pou, skill, offset_scale, n, rng)` → `(shared_err, soul_err)` — a user whose true head is `skill.true_W + offset`; streams `n` samples; returns mean shared-only error vs soul-adapted error.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pou_soul.py
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.players import train_head  # noqa: E402
from pou.soul import PersonalSoul, soul_benefit  # noqa: E402


class TestSoul(unittest.TestCase):
    def setUp(self):
        self.pou = Pou(input_dim=8, hidden=16, seed=0)
        self.reg = SkillRegistry()
        rng = np.random.default_rng(8)
        self.skill = random_linear_skill("a", self.pou, 1, 80, rng)
        register_skill(self.pou, self.reg, self.skill)
        # bring the shared head close to the average truth first
        self.pou.apply_delta({"a": train_head(self.pou, "a", self.skill.trial_X,
                                               self.skill.trial_T, steps=300, lr=0.5)})

    def test_soul_D_starts_zero_and_adapts(self):
        soul = PersonalSoul(self.pou, "a")
        self.assertTrue(np.allclose(soul.D, 0.0))
        soul.predict_and_adapt(np.ones(8), np.array([0.5]))
        self.assertFalse(np.allclose(soul.D, 0.0))

    def test_soul_beats_shared_only_on_user_data(self):
        shared_err, soul_err = soul_benefit(self.pou, self.skill,
                                            offset_scale=0.5, n=200,
                                            rng=np.random.default_rng(9))
        self.assertLess(soul_err, shared_err)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_pou_soul -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pou.soul'`.

- [ ] **Step 3: Write minimal implementation**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_pou_soul -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add pou/soul.py tests/test_pou_soul.py
git commit -m "pou: personal soul (private Hebbian personalization on a head)"
```

---

### Task 8: Demo + full-suite verification

**Files:**
- Create: `pou/demo_pou.py`
- Test: (none new) — this task verifies the whole suite stays green and the demo runs.

**Interfaces:**
- Consumes: everything above.
- Produces: a runnable `python3 -m pou.demo_pou` that prints the skill-levels-rising chart, the gate's poison-rejection record, the contributor leaderboard, and the personal-soul benefit.

- [ ] **Step 1: Write the demo**

```python
# pou/demo_pou.py
"""Demo: the Pou game in one run -- a crowd raises a shared multi-skill creature,
the gate rejects poison/lazy, points reward honest players, and a private soul
beats shared-only on a user's own data.

    python3 -m pou.demo_pou
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from pou.model import Pou  # noqa: E402
from pou.registry import SkillRegistry, random_linear_skill, register_skill  # noqa: E402
from pou.scoring import score  # noqa: E402
from pou.players import HonestPlayer, LazyPlayer, PoisonDegradePlayer, PoisonTrojanPlayer  # noqa: E402
from pou.simulator import run  # noqa: E402
from pou.soul import soul_benefit  # noqa: E402


def _bar(frac, width=30):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "#" * n + "." * (width - n)


def main():
    rng = np.random.default_rng(config.SEED)
    pou = Pou(input_dim=8, hidden=24, seed=config.SEED)
    reg = SkillRegistry()
    for nm in ("emotion", "memory", "rhythm"):
        register_skill(pou, reg, random_linear_skill(nm, pou, 1, 120, rng))

    players = [
        HonestPlayer("alice", "emotion"), HonestPlayer("bob", "memory"),
        HonestPlayer("carol", "rhythm"), HonestPlayer("dave", "emotion"),
        LazyPlayer("lazy_lou", "memory"),
        PoisonDegradePlayer("troll_tom", "rhythm"),
        PoisonTrojanPlayer("trojan_ty", "emotion", "memory"),
    ]
    start = score(pou, reg)
    hist = run(pou, reg, players, rounds=25, rng=np.random.default_rng(config.SEED + 1))
    end = {k: v[-1] for k, v in hist["levels"].items()}

    print("=" * 64)
    print("  Pou: a shared creature raised by a crowd (Phase 1 simulation)")
    print("=" * 64)
    print("  skill levels (start -> end):\n")
    for k in reg.ratified():
        print(f"   {k:<8} {start[k]:.2f} -> {end[k]:.2f}  {_bar(end[k])}")

    bad = [(n, k) for (n, k, acc) in hist["decisions"] if k in ("lazy", "poison") and acc]
    n_bad = sum(1 for (_, k, _) in hist["decisions"] if k in ("lazy", "poison"))
    print(f"\n  gate: {n_bad} bad proposals seen, {len(bad)} let through "
          f"(should be 0).")

    print("\n  contributor leaderboard (points = measured improvement):")
    for name, pts in sorted(hist["points"].items(), key=lambda kv: -kv[1]):
        print(f"     {name:<12} {pts:.3f}")

    shared_err, soul_err = soul_benefit(pou, reg.skills["emotion"], offset_scale=0.5,
                                        n=300, rng=np.random.default_rng(config.SEED + 2))
    print("\n  personal soul on 'emotion' (one user's private layer):")
    print(f"     shared-only error: {shared_err:.4f}")
    print(f"     with soul error:   {soul_err:.4f}  ({(1 - soul_err / shared_err) * 100:.0f}% lower)")
    print("=" * 64)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the demo**

Run: `python3 -m pou.demo_pou`
Expected: skill levels rise toward ~1.0; "0 let through"; honest players top the leaderboard with lazy/poison absent; soul error lower than shared-only.

- [ ] **Step 3: Run the full test suite**

Run: `python3 -m unittest discover tests`
Expected: OK — all prior tests plus the 6 new `test_pou_*` modules pass.

- [ ] **Step 4: Update the README modules table**

Add to `README.md` under the Modules table:

```markdown
| `pou/` | Phase-1 simulation of the collaborative shared-creature game (see docs/superpowers/specs/2026-06-30-plasticnet-pou-design.md) |
```

- [ ] **Step 5: Commit**

```bash
git add pou/demo_pou.py README.md
git commit -m "pou: end-to-end demo + README entry (Phase 1 simulation complete)"
```

---

## Self-Review

**Spec coverage:** §3 shared body + personal soul → Tasks 1 (Pou) + 7 (soul). §4 Skill Registry + do-no-harm gate → Tasks 2 + 4. §5 proof-of-learning + round loop → Tasks 3 + 6. §6 recognition (points/leaderboard) → Task 6 (`points`) + Task 8 (leaderboard). §10 components (`model`, `registry`, `scoring`, `gate`, `players`, `simulator`, `demo_pou`, tests, personal soul) → Tasks 1–8. §10 success criteria (levels rise, poison/forgetting rejected, points concentrate, soul beats shared-only) → Task 6 tests + Task 7 test + Task 8 demo. Open-ended growth (`add_head` / `add_skill`) → Tasks 1–2. No gaps.

**Placeholder scan:** every step has concrete code or an exact command + expected output. No TBD/TODO.

**Type consistency:** delta is `dict[str, ndarray(out,hidden)]` everywhere (`apply_delta`, players, simulator). `score`/level dicts are `dict[str,float]` across scoring, gate, simulator. `train_head` returns a delta array (used by players). `Pou.predict` returns `(n, out)`; soul uses `features(x)[0]` for the single-vector path. Player `.kind` strings (`"honest"|"lazy"|"poison"`) match the simulator's `decisions` and the demo's filter. Consistent.
