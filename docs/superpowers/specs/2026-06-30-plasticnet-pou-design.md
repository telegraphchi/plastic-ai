# Pou — a collaboratively-trained shared AI creature (no blockchain)

- **Status:** draft for review
- **Date:** 2026-06-30
- **Builds on:** the plastic voice-psychology repo (`baseline.py`, `plastic.py`,
  `brain.py`, `temporal.py`) — those models are the seed of the shared creature.

## 1. The idea in one paragraph

**Pou** is a single, shared, public AI creature that anyone can train and everyone
can watch grow — a globally-raised AI. Volunteers ("players") improve the *shared*
Pou by training it locally and submitting updates; an update only takes effect if it
*provably* improves the Pou without breaking what it already knows
(**proof-of-learning** + a **do-no-harm gate**). On top of the shared creature, each
person may keep a tiny **private personalization layer** that adapts the Pou to them
and never leaves their device (**shared body + personal soul**). It is framed as a
game — training the Pou is the play, the proof-of-learning score is the points, and
contribution earns **recognition** (levels, attribution, leaderboard). **No
blockchain and no token**: a normal coordinator service holds the shared state, the
way Folding@home / Wikipedia / Zooniverse run on purpose and recognition, not crypto.

## 2. Goals / non-goals

**Goals**
- One shared, public creature whose current state everyone sees and can train.
- Open-ended growth: the set of skills the Pou can learn expands over time, proposed
  by the community — not fixed by a central authority.
- A safety mechanism that lets a crowd train one model without degrading it
  (anti-poison, anti-forgetting).
- Restore personalization + privacy via an optional, private per-user layer.
- A game/recognition loop that rewards *measured* contribution.

**Non-goals**
- **No blockchain, no token, no smart contracts, no on-chain consensus.** Trust comes
  from a coordinator running proof-of-learning, not from crypto-economics.
- No real networking in Phase 1 (simulated first).
- Human-level reading/writing or large language ability (out of scale — needs orders
  of magnitude more size + Transformers; see the read/write discussion).

## 3. Core architecture — "shared body + personal soul"

```
   SHARED BODY (public, collectively trained)          PERSONAL SOUL (private, local)
   ┌──────────────────────────────────────────┐        ┌──────────────────────────┐
   │ front door → backbone/trunk → reservoir   │        │ a small per-user H layer │
   │           → multi-ability SKILL heads      │  +     │ adapts the Pou to YOU     │
   │ (this IS the integrated model we built)    │        │ never uploaded (~KB)      │
   └──────────────────────────────────────────┘        └──────────────────────────┘
            ▲ everyone trains this one                       ▲ only you train this
```

- **Shared body** = the integrated Pou: the Fourier front door, the frozen reservoir
  (memory of order, `temporal.py`), the trunk, and a growing set of **skill heads**
  (`brain.py`). One public artifact, versioned, content-hash verified.
- **Personal soul** = an optional private `H` (Hebbian fast-weights from `plastic.py`)
  layered on top, on the user's device. Restores personalization and privacy; it is
  *not* part of the shared object and is never submitted.
- This is federated-learning-with-personalization-layers: the body is trained by the
  federation; the soul is trained only by its owner.

## 4. Trust & safety — how open-ended stays safe (the part that replaces the chain)

Without crypto staking, **the do-no-harm gate is the entire defense** — and it is
identity-independent, so it holds even against many fake accounts.

**Skill Registry (the evolving exam).** A public, versioned list of skills; each has
a held-out **trial set**. "Open-ended" = the registry grows. A player proposes a new
skill = *(a new skill head + a trial set)*; the coordinator/community ratifies it is
well-formed and non-trivial. Each skill maps to a `brain.py` head; the trunk/reservoir
stay shared.

**Do-no-harm gate (the immune system).** A submitted update is accepted **iff it
improves ≥1 skill AND regresses none of the others beyond a small ε.** This defends
against poisoning (harm rejected), catastrophic forgetting (regression rejected), and
defines "better" (per-skill on the registry). A poison update fails the gate no matter
how many accounts submit it — which is why we can skip staking.

**Exam hygiene.** Trial sets are held privately by the coordinator/validators and
rotated; the public sees skill *levels* (aggregate scores), not the exact test items —
otherwise players overfit the exam (Goodhart / benchmark leakage).

## 5. Roles & the game loop

Roles: **Players/Trainers** (download the Pou, train locally, submit updates),
**Validators** (the coordinator plus optional trusted community members who run trials
and score), **Coordinator** (the host service: holds shared state, runs the gate,
aggregates accepted updates, publishes new versions), **Skill Proposers** (propose new
skill + trial set), **Spectators** (watch the live Pou and use it).

One round:
1. Coordinator publishes current Pou + Skill Registry.
2. Players train locally, submit a `delta`.
3. Validators score each candidate against the registry trials.
4. **Do-no-harm gate**: accept the deltas that improve something and break nothing.
5. Coordinator aggregates accepted deltas → new Pou version.
6. **Recognition:** contributors get points ∝ their measured gain; the leaderboard and
   each skill's "taught by" attribution update.

## 6. Recognition economy (no token)

| mechanism | purpose |
|---|---|
| Contribution points ∝ measured gain | reward *real* improvement (proof-of-learning) |
| Skill attribution ("you taught skill X") | identity, pride, ownership of a skill |
| Leaderboard / levels / badges | status and friendly competition |
| Watching the shared creature grow | the intrinsic hook — the actual fun |

**Why this is enough:** Folding@home, Wikipedia, SETI@home, and Zooniverse all drew
massive volunteer effort with **no payment** — purpose + recognition + visible impact.
Pou's hook is the same, plus the delight of a living creature you collectively raise.

## 7. Data model & the public Pou state

- **Coordinator store:** the registry, contribution scores, leaderboard, version
  history (an ordinary database — no chain).
- **Blob store:** the Pou weights for each version (content-addressed; a hash lets a
  client verify it downloaded the real current Pou) and the (private) trial sets.
- **Public "current state of Pou"** has three faces: the verifiable **artifact**
  (downloadable to train), the **dashboard** (skill levels, version history,
  contributors, leaderboard), and **live interaction** (feed it input, watch it respond
  now). Everyone sees the same state because the coordinator serves one canonical Pou.

## 8. Threat model & honest limits

| threat | defense | residual risk |
|---|---|---|
| Poisoning | do-no-harm gate (identity-independent) | subtle backdoors that pass trials |
| Catastrophic forgetting | do-no-harm gate (regress none > ε) | aggregation interference across skills |
| Sybil / spam | accounts + rate limits; the gate makes poison-by-sybil pointless | resource exhaustion / spam volume |
| Exam leakage (Goodhart) | private, rotating trials | "level" ≠ true capability |
| Coordinator is trusted | it's a normal hosted service | single point of trust/failure (accepted) |

**Limits we will not gloss over:** (1) the coordinator is **trusted** — dropping the
blockchain means we accept a central host (the honest trade for simplicity; that was
the chain's only real job). (2) Proof-of-learning *measures* usefulness, it does not
*prove* honest computation — but since the coordinator re-runs the trials itself, a
player cannot fake a score; they can only waste their own effort. (3) Players submit
updates derived from their voice; federated keeps raw audio local, but deltas can leak
(gradient inversion) — needs secure aggregation / differential privacy (later phase).
The personal soul stays local and mitigates this.

## 9. Build phases (each its own spec → plan → build)

```
  Phase 1  Pou core + do-no-harm gate, SIMULATED (this repo, NumPy-only)        ◄── build first
  Phase 2  Real client/coordinator federation (clients train, server gates+aggregates, blob store)
  Phase 3  Web game UX (public Pou dashboard, skill levels, leaderboard, live interaction, proposals)
  Phase 4  Hardening (secure aggregation / DP, anti-spam/sybil, validator help, audits)
```

(Removed the former chain/token phase entirely.)

## 10. Phase 1 — detailed spec (what we build now)

A NumPy-only simulation of the Pou game that **proves the mechanism** — no network, no
chain. Built as a new package `pou/` in this repo, reusing the existing models.

**Components & interfaces**
- `pou/model.py` — `Pou`: the shared creature = trunk + reservoir + a dict of skill
  heads (reuse `brain.py`/`temporal.py`/`baseline.py`). Methods: `predict(x, skill)`,
  `clone()` (deep copy for candidate updates), `apply_delta(delta)`,
  `personal_soul(user)` (optional `plastic.PlasticModel`-style local H).
- `pou/registry.py` — `SkillRegistry`: ordered skills, each `(head_id, trial_X, trial_T)`;
  `add_skill(name, trial)`, `ratify(name)`, `version`.
- `pou/scoring.py` — `score(pou, registry) -> {skill: level}` (proof-of-learning):
  evaluate the Pou on each skill's held-out trial set.
- `pou/gate.py` — `accept(before, after, eps) -> bool` + the gain measure: improves ≥1
  skill and regresses none beyond `eps`.
- `pou/players.py` — player behaviors that each produce a candidate `delta`:
  `HonestPlayer` (real improvement), `LazyPlayer` (no-op / noise), `PoisonPlayer`
  (degrades a skill / plants a backdoor).
- `pou/simulator.py` — the round loop: publish Pou → players submit deltas →
  score+gate each → aggregate accepted → update levels → assign points ∝ gain → repeat
  T rounds. Records history.
- `pou/demo_pou.py` — runs the simulation; ASCII charts of skill levels rising over
  rounds, poison-rejection rate, the contributor leaderboard; and a "personal soul"
  panel showing a user's private H beating shared-only on their own data.
- `tests/` (TDD, stdlib `unittest`): gate accepts genuine improvement; gate rejects
  poison; gate rejects forgetting; registry add/ratify + versioning; points ∝ measured
  gain; end-to-end sim (levels rise, poison/lazy rejected, points concentrate on honest
  players); personal soul reduces a user's error.

**Success criteria (measurable, honest)**
- Over T simulated rounds with a mix of honest / lazy / poison players: the Pou's
  registry skill-levels **rise**; the gate **rejects** poison and forgetting (report
  the gate's precision/recall); **points concentrate** on genuine contributors; and
  the optional **personal soul** further lowers a user's error vs shared-only. If any
  of these fail, we report it honestly — the result is the result.

## 11. Open questions (later phases, not Phase 1)

- Aggregation rule for many accepted deltas toward different skills (Phase 1 starts
  with per-head routing, since skills map to heads).
- How much validation to decentralize to trusted community members vs the coordinator
  (Phase 2/4).
- Secure aggregation / differential privacy choice (Phase 4).
