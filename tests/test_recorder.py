"""Tests for the recorder's pure logic (no microphone needed)."""
import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import recorder  # noqa: E402


class TestRecorder(unittest.TestCase):
    def test_arecord_cmd_has_rate_duration_and_path(self):
        cmd = recorder.arecord_cmd(seconds=3, path="clips/x.wav")
        self.assertIn("arecord", cmd[0])
        self.assertIn(str(config.SAMPLE_RATE), cmd)
        self.assertIn("3", cmd)
        self.assertEqual(cmd[-1], "clips/x.wav")

    def test_append_label_writes_header_then_rows(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "labels.csv")
            recorder.append_label(csv_path, "clips/a.wav", "2026-06-09T10:00:00",
                                  valence=4, arousal=2, emotion="calm")
            recorder.append_label(csv_path, "clips/b.wav", "2026-06-09T10:05:00",
                                  valence=2, arousal=5, emotion="")
            with open(csv_path) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["path"], "clips/a.wav")
            self.assertEqual(rows[0]["valence"], "4")
            self.assertEqual(rows[1]["arousal"], "5")
            # header fields present
            self.assertEqual(
                set(rows[0].keys()),
                {"path", "timestamp", "valence", "arousal", "emotion"},
            )

    def test_clamp_rating_rejects_out_of_range(self):
        self.assertEqual(recorder.clamp_rating("3"), 3)
        with self.assertRaises(ValueError):
            recorder.clamp_rating("9")
        with self.assertRaises(ValueError):
            recorder.clamp_rating("notanumber")


if __name__ == "__main__":
    unittest.main()
