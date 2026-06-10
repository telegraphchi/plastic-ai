#!/usr/bin/env bash
# End-to-end test: runs the whole pipeline the way a user would and checks the
# results. Exits 0 only if every step passes. Run:  bash e2e_test.sh
#
# Steps: unit tests -> synthetic experiment (infer + forecast) -> demo voices
#        -> recorded-data path on generated WAVs.

cd "$(dirname "$0")"
PY=python3
PASS=0
FAIL=0
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

ok()   { echo "  PASS: $1"; PASS=$((PASS + 1)); }
bad()  { echo "  FAIL: $1"; FAIL=$((FAIL + 1)); }

# assert that the output of a command contains a string
assert_contains() {  # <description> <needle> <text>
  if printf '%s' "$3" | grep -qF "$2"; then ok "$1"; else
    bad "$1 (expected to find: $2)"; printf '    --- output ---\n%s\n' "$3" | sed 's/^/    /'
  fi
}

assert_file() {  # <description> <path>
  if [ -s "$2" ]; then ok "$1"; else bad "$1 (missing/empty: $2)"; fi
}

echo "==> [1/6] unit tests"
if OUT="$($PY -m unittest discover -q tests 2>&1)"; then
  ok "unit suite passes"
else
  bad "unit suite"; printf '%s\n' "$OUT" | tail -20 | sed 's/^/    /'
fi

echo "==> [2/6] synthetic experiment (infer-now)"
OUT="$($PY experiment.py --synthetic 2>&1)"
assert_contains "plastic beats static (infer)" "plastic beats static: True" "$OUT"
assert_contains "reports an improvement %"      "% error removed"            "$OUT"
assert_file     "infer learning curve PNG"      "results/learning_curve_infer.png"
assert_file     "infer summary JSON"            "results/summary_infer.json"

echo "==> [3/6] synthetic experiment (forecast-next)"
OUT="$($PY experiment.py --synthetic --mode forecast-next 2>&1)"
assert_contains "plastic beats static (forecast)" "plastic beats static: True" "$OUT"
assert_file     "forecast learning curve PNG"     "results/learning_curve_forecast.png"

echo "==> [4/6] demo voices saved as WAV"
OUT="$($PY demo_voices.py 2>&1)"
assert_contains "demo script reports clips" "demo voices to" "$OUT"
assert_file     "a demo WAV exists"         "results/demo_voices/neutral.wav"

echo "==> [5/6] scenarios: Maya's week + voice recovery"
OUT="$($PY scenario.py 2>&1)"
assert_contains "scenario runs the week"      "Maya's week" "$OUT"
assert_contains "scenario reports error removed" "% error removed" "$OUT"
assert_file     "scenario plot PNG"           "results/scenario_maya.png"
OUT="$($PY scenario.py --recovery 2>&1)"
assert_contains "recovery scenario runs"      "Voice comes back" "$OUT"
assert_file     "recovery plot PNG"           "results/scenario_recovery.png"

echo "==> [6/6] recorded-data path on generated WAVs"
# Build a small labelled dataset of real WAV files, then run --data on it.
$PY - "$TMP" <<'PY'
import sys
import numpy as np
import config, fourier, recorder, synth
out = sys.argv[1]
rng = np.random.default_rng(0)
V, A, D = synth.mood_trajectory(12, rng, 0.0, 1.0)
csv_path = f"{out}/labels.csv"
for i, (v, a, d) in enumerate(zip(V, A, D)):
    wav = f"{out}/clip_{i:02d}.wav"
    fourier.write_wav(wav, synth.synth_clip(v, a, d, rng))
    recorder.append_label(csv_path, wav, f"2026-06-10T10:{i:02d}:00",
                          config.denormalize_label(v), config.denormalize_label(a))
print("built dataset")
PY
OUT="$($PY experiment.py --data "$TMP" 2>&1)"
assert_contains "recorded-data run produces a result" "late MSE" "$OUT"

echo
echo "================  $PASS passed, $FAIL failed  ================"
[ "$FAIL" -eq 0 ]
