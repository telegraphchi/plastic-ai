"""Demo: 'many small teams' -- one shared trunk, two localized abilities, each
with its own fast memory.

Abilities:
  mood   = (valence, arousal)        -- the original task
  stress = tanh(arousal - valence)   -- a SECOND ability derived from the voice

One frozen backbone (jointly trained on both) supplies shared perception. Each
ability has its own fast-weight memory H. We show two things:

  1) personalization: on a drifting voice, BOTH heads beat the frozen backbone,
     each adapting in its own head.
  2) localization: if we then teach ONLY 'stress' for a while, the 'stress'
     memory changes while the 'mood' memory stays exactly as it was -- abilities
     live in different places and do not disturb each other.

    python3 demo_brain.py
"""
import numpy as np

import config
import fourier
import synth
from baseline import StaticModel
from brain import MultiAbilityModel

ABILITIES = [("mood", [0, 1]), ("stress", [2])]


def _features(V, A, D, rng):
    return np.array([
        fourier.samples_to_features(synth.synth_clip(v, a, d, rng))
        for v, a, d in zip(V, A, D)
    ])


def _stress(V, A):
    """A second 'ability' read from the same voice: high arousal + low valence."""
    return np.tanh(0.9 * (np.asarray(A) - np.asarray(V)))


def _mse(y, t):
    return float(np.mean((np.asarray(y) - np.asarray(t)) ** 2))


def main():
    rng = np.random.default_rng(config.SEED)

    # --- calibration: train ONE backbone jointly on both abilities, then freeze ---
    Vc, Ac, Dc = synth.mood_trajectory(150, rng, 0.0, 0.0)
    Xc = _features(Vc, Ac, Dc, rng)
    Tc = np.stack([Vc, Ac, _stress(Vc, Ac)], axis=1)        # 3 outputs: V, A, stress
    mu, sd = Xc.mean(axis=0), Xc.std(axis=0) + config.EPS
    bb = StaticModel(input_dim=config.FEATURE_DIM, output_dim=3, seed=config.SEED)
    bb.train((Xc - mu) / sd, Tc)
    bb.freeze()
    model = MultiAbilityModel(bb, ABILITIES)

    # --- drifting stream: teach BOTH abilities; compare plastic vs frozen backbone ---
    Vs, As, Ds = synth.mood_trajectory(220, rng, 0.0, 0.6)
    Z = (_features(Vs, As, Ds, rng) - mu) / sd
    Ss = _stress(Vs, As)
    targets = {"mood": np.stack([Vs, As], axis=1), "stress": Ss[:, None]}
    static_err = {"mood": [], "stress": []}
    plastic_err = {"mood": [], "stress": []}
    for i in range(len(Z)):
        h = bb.hidden(Z[i])                                 # frozen backbone (no adapting)
        for name, idx in ABILITIES:
            static_err[name].append(_mse(bb.W2[idx] @ h + bb.b2[idx], targets[name][i]))
        out = model.predict_and_adapt(Z[i], {k: targets[k][i] for k in targets})
        for name, _ in ABILITIES:
            plastic_err[name].append(_mse(out[name], targets[name][i]))

    half = len(Z) // 2
    print("=" * 64)
    print("  one shared trunk -> two localized abilities, each with own H")
    print("=" * 64)
    print(f"  shared hidden trunk: {config.HIDDEN_SIZE} neurons (W1,b1) -- frozen")
    print("  each ability = a head (slice of W2) + its OWN fast memory H\n")
    print("  1) personalization on a drifting voice (late-window MSE):\n")
    print("     ability   static(frozen)   plastic(own H)   error removed")
    for name, _ in ABILITIES:
        s = float(np.mean(static_err[name][half:]))
        p = float(np.mean(plastic_err[name][half:]))
        print(f"     {name:<8}  {s:>10.4f}     {p:>10.4f}      {(s - p) / s * 100:>5.0f}%")

    # --- localization: now teach ONLY stress; mood memory must not move ---
    mood_before = model.ability_memory("mood").copy()
    stress_before = model.ability_memory("stress").copy()
    Vx, Ax, Dx = synth.mood_trajectory(40, rng, 0.6, 0.8)
    Zx = (_features(Vx, Ax, Dx, rng) - mu) / sd
    Sx = _stress(Vx, Ax)
    for i in range(len(Zx)):
        model.predict_and_adapt(Zx[i], {"stress": [Sx[i]]})    # 'mood' deliberately NOT taught

    dmood = float(np.linalg.norm(model.ability_memory("mood") - mood_before))
    dstress = float(np.linalg.norm(model.ability_memory("stress") - stress_before))
    print("\n  2) localization -- then we teach ONLY 'stress' for 40 clips:\n")
    print(f"     change in 'mood'   memory:  {dmood:.6f}   <- untouched (stayed put)")
    print(f"     change in 'stress' memory:  {dstress:.6f}   <- learned on its own")
    print("\n  => abilities share one perception but live in separate places:")
    print("     teaching one does not overwrite another. That is localization.")
    print("=" * 64)


if __name__ == "__main__":
    main()
