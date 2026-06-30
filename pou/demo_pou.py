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
