# Plastic Voice-Psychology PoC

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

## Quick start

```bash
# Run all tests
python -m unittest discover tests

# Prove "plastic beats static" on synthetic voice-like data (no mic needed)
python experiment.py --synthetic

# Forecast-next mode: predict your NEXT clip's mood from how you sound now
python experiment.py --synthetic --mode forecast-next

# Record your own voice clips with mood/energy labels
python recorder.py

# Run the experiment on your recorded clips -> results/learning_curve_infer.png
python experiment.py --data clips/                       # infer-now (default)
python experiment.py --data clips/ --mode forecast-next  # time-series forecast
```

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
| `experiment.py` | replay clips through both models, record errors |
| `metrics.py` | learning-curve plot + JSON summary |
| `recorder.py` | record + label voice clips via arecord |
| `config.py` | shared constants and seeds |
