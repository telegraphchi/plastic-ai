"""Test the demo-voice generator writes playable WAV files."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fourier  # noqa: E402
import demo_voices  # noqa: E402


class TestDemoVoices(unittest.TestCase):
    def test_make_demo_clips_writes_readable_wavs(self):
        with tempfile.TemporaryDirectory() as d:
            clips = demo_voices.make_demo_clips(d)
            self.assertGreaterEqual(len(clips), 4)
            for path, label in clips:
                self.assertTrue(os.path.exists(path))
                samples = fourier.read_wav(path)
                self.assertGreater(len(samples), 0)


if __name__ == "__main__":
    unittest.main()
