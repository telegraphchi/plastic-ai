# Design: Plastic (Hebbian) Voice-Psychology Personalization PoC

Date: 2026-06-09

## Problem

Ordinary neural networks are **frozen** after training. At use time their weights never
change, so they only ever model the "average person" from their training set. They cannot
*get to know an individual*. We want to test whether a network with **plasticity** — weights
that keep updating during use, like a brain rewiring itself — can continually personalize to
one person and beat a frozen model, while staying cheap enough to run on an ordinary laptop.

## Claim under test

> A small network with a **Hebbian fast-weights** layer that keeps adapting on-device will
> predict a person's mood/energy from their **voice** better than a frozen ("static") model
> as that person's voice/state drifts over time.

## Concepts (plain language)

- **Neuron**: weighted sum of inputs → squashing function. Weights are the memory.
- **Static net**: trained once, then frozen. Same for everybody.
- **Plasticity**: some weights keep changing *during use*. Two memories: a frozen *backbone*
  (general knowledge) plus *fast weights* (this person's personal twist).
- **Hebbian rule**: "neurons that fire together wire together" — a local update needing only
  pre- and post-activation, no backprop, so it is cheap on-device.
- **Fourier front door**: raw audio → short-time Fourier transform → which frequencies are
  present (a spectrogram). Voice mood/tone shows up as frequency patterns the net learns from.

## Approach

- **Front door**: audio → STFT (`np.fft`) → compact log-band spectral features.
- **Learning method (novelty)**: Approach A — frozen backbone + local Hebbian fast-weights
  layer that adapts online. (Approach C, learning the plasticity rule itself, is a stretch.)
- **Task**: regress a 2-D psychological state (valence = calm↔stressed, arousal =
  sleepy↔energized) from each voice clip. Optional categorical emotion head is a stretch.
- **Data**: the user's own voice recorded live via `arecord`, each clip self-labelled. Clips
  are saved and replayed so experiments are reproducible.

## Single-speaker "beats static" setup

A static *population* model needs many people; with one speaker we instead define:

- **STATIC** = train on the first recording session, then freeze.
- **PLASTIC** = same starting point, but keeps Hebbian-adapting across later clips.

As the user's voice/mood drifts, the plastic model keeps tracking while the frozen one goes
stale. Headline result = plastic rolling MSE drops below static rolling MSE.

## Architecture (modules)

```
recorder.py    arecord subprocess + label prompts -> clips/*.wav, labels.csv
fourier.py     wav -> Hann-windowed STFT -> log band energies -> clip feature vector  [pure numpy]
baseline.py    numpy MLP, train on session 1, then FREEZE (static model)
plastic.py     same frozen backbone + Hebbian fast-weights, adapts every clip   [CORE]
experiment.py  replay clips through both models; record error vs #clips
metrics.py     rolling MSE, learning-curve PNG + summary.json
config.py      shared constants and seeds
```

## Plasticity math (Approach A)

```
h  = relu(W1 @ features + b1)                  # frozen backbone hidden activation
y  = W_out @ h + alpha * (H @ h)               # prediction (H = fast weights, shape [2, hidden])
# after seeing true label t (error-modulated local Hebbian update):
H  = clip( (1 - lambda) * H + eta * outer(t - y, h) )
```

Local (uses only post-error and pre-activation), bounded (decay + clip), O(2*hidden)/clip.

## Testing (TDD)

- fourier: a pure tone's energy lands in the correct frequency band.
- baseline: trains; weights provably unchanged after `predict`.
- plastic: on a drifting synthetic stream, plastic rolling error < static; `H` stays bounded;
  fixed seed reproduces.
- experiment validated on synthetic features before any mic recording.

## Scope

- **CORE**: record→label→Fourier→ (static vs Hebbian-plastic) →valence/arousal→ reproducible
  "plastic beats stale static" plot.
- **STRETCH**: emotion-category head; Approach C (meta-learned plasticity); forecast-next mode.
