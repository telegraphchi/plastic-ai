# Plastic Voice-Psychology PoC

> 🇮🇷 نسخهٔ فارسی: [README.fa.md](README.fa.md)

A research proof-of-concept: a small neural network with **plasticity** (Hebbian fast-weights
that keep updating *during use*) that **continually personalizes to one person's voice** to
infer their psychological state (mood = valence, energy = arousal).

**Claim under test:** the plastic model beats a frozen ("static") model as the person's voice
drifts over time — running cheaply on an ordinary laptop (no GPU, no cloud).

See the full design in
[`docs/superpowers/specs/2026-06-09-plastic-voice-psychology-design.md`](docs/superpowers/specs/2026-06-09-plastic-voice-psychology-design.md).

## How it works

```
voice -> Fourier (STFT) -> spectral features -> [frozen backbone + Hebbian fast-weights] -> (valence, arousal)
                                                                  ^ keeps adapting to YOU
```

## Requirements

- Python 3.12, `numpy`, `matplotlib` (already common; no GPU).
- `arecord` (ALSA) for live recording on Linux.
- *(optional)* `soundfile` to read compressed audio like `.ogg`/`.flac`:
  `pip install --user soundfile`. WAV works without it. (WAV is lossless and
  preferred for analysis; compressed formats are decoded + resampled to 16 kHz.)

## Quick start

```bash
# Run all unit tests
python3 -m unittest discover tests

# Full end-to-end test (pipeline + experiments + demo): exits 0 only if all pass
bash e2e_test.sh

# Prove "plastic beats static" on synthetic voice-like data (no mic needed)
python3 experiment.py --synthetic

# Forecast-next mode: predict your NEXT clip's mood from how you sound now
python3 experiment.py --synthetic --mode forecast-next

# Save synthetic voices as .wav so you can LISTEN to them (results/demo_voices/)
python3 demo_voices.py

# Story-driven scenario: one person ('Maya') over a week of drifting voice/mood
python3 scenario.py
python3 scenario.py --recovery   # voice drifts away then returns (re-adaptation)

# Record your own voice clips with mood/energy labels
python3 recorder.py

# Run the experiment on your recorded clips -> results/learning_curve_infer.png
python3 experiment.py --data clips/                       # infer-now (default)
python3 experiment.py --data clips/ --mode forecast-next  # time-series forecast

# Persistent personalization: save your adapted model, then continue next session
python3 experiment.py --data clips/ --save-model clips/me.npz    # save backbone + your H + standardizer
python3 experiment.py --data clips_newer/ --load-model clips/me.npz  # resume adapting (no retraining)

# Show what saving actually buys: error right after an app "restart", saved vs not
python3 demo_persist.py                          # infer-now (default)
python3 demo_persist.py --mode forecast-next     # same ~79% benefit for forecasting

# "Many small teams": one shared trunk, two abilities (mood + stress), each with its
# own fast memory -- shows independent personalization + localization
python3 demo_brain.py

# Memory of order: a frozen recurrent reservoir recalls earlier clips (a snapshot can't);
# memory fades with distance, and a bigger reservoir remembers more
python3 demo_temporal.py

# Continual (online) training: an RLS readout tracks a drifting rule clip-by-clip,
# while a once-trained readout goes stale
python3 demo_continual.py
```

> Note: this machine has `python3` (not `python`).

## Prediction modes

| Mode | What it predicts |
|------|------------------|
| `infer-now` (default) | this clip's (valence, arousal) from this clip's voice |
| `forecast-next` | the *next* clip's mood from the current clip — treats mood as a time series |

## Modules

| File | Job |
|------|-----|
| `fourier.py` | audio -> STFT -> log-band spectral feature vector |
| `baseline.py` | numpy MLP, trained then frozen (the static model) |
| `plastic.py` | frozen backbone + Hebbian fast-weights (the plastic model) |
| `brain.py` | one shared trunk + several localized ability heads, each with its own fast memory H |
| `temporal.py` | frozen recurrent reservoir (Echo State Net) = memory of order; + plastic readout; + online RLS readout |
| `experiment.py` | replay clips through both models, record errors |
| `metrics.py` | learning-curve plot + JSON summary |
| `recorder.py` | record + label voice clips via arecord (skips silent clips via VAD) |
| `vad.py` | voice activity detection — is there speech in this clip? |
| `synth.py` | synthetic drifting-voice person (for mic-free experiments) |
| `demo_voices.py` | save synthetic voices as playable .wav files |
| `demo_persist.py` | demo: how serializing (save/load H) preserves personalization across a restart |
| `demo_brain.py` | demo: shared trunk + two abilities (mood, stress) — independent personalization + localization |
| `demo_temporal.py` | demo: reservoir memory of order — recall earlier clips, memory fades with distance, size helps |
| `demo_continual.py` | demo: online (RLS) readout tracks a drifting rule clip-by-clip; batch-once goes stale |
| `scenario.py` | story-driven test: one person ('Maya') over a drifting week |
| `config.py` | shared constants and seeds |
| `e2e_test.sh` | end-to-end test of the whole pipeline |
| `pou/` | Phase-1 simulation of the collaborative shared-creature game (see docs/superpowers/specs/2026-06-30-plasticnet-pou-design.md) |
