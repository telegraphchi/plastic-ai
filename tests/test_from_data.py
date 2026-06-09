"""Covers the recorded-data path end to end using on-disk WAV files.

Builds real WAV files + a labels.csv (exactly the format recorder.py produces),
then runs experiment.run_from_data on them -- no microphone involved.
"""
import os
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import experiment  # noqa: E402
import recorder  # noqa: E402
import synth  # noqa: E402


def write_wav(path, samples):
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(config.SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


class TestFromData(unittest.TestCase):
    def test_run_from_data_on_real_wav_files(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "labels.csv")
            # 12 clips with drifting voice; valence/arousal recorded on the 1-5 scale.
            V, A, D = synth.mood_trajectory(12, rng, drift_start=0.0, drift_end=1.0)
            for i, (v, a, drift) in enumerate(zip(V, A, D)):
                wav = os.path.join(d, f"clip_{i:02d}.wav")
                write_wav(wav, synth.synth_clip(v, a, drift, rng))
                recorder.append_label(
                    csv_path, wav, f"2026-06-09T10:{i:02d}:00",
                    valence=config.denormalize_label(v),
                    arousal=config.denormalize_label(a),
                )
            result = experiment.run_from_data(d)
            self.assertIn("plastic_late", result)
            self.assertEqual(result["n"], 12 - max(3, int(12 * 0.4)))

    def test_run_from_data_requires_enough_clips(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "labels.csv")
            wav = os.path.join(d, "only.wav")
            write_wav(wav, synth.synth_clip(0.0, 0.0))
            recorder.append_label(csv_path, wav, "2026-06-09T10:00:00", 3, 3)
            with self.assertRaises(ValueError):
                experiment.run_from_data(d)


if __name__ == "__main__":
    unittest.main()
