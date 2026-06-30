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
