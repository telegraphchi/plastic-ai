"""Record + label voice clips for the personalization experiment.

Records short clips from the microphone via `arecord` (ALSA) and asks you to
self-rate your mood after each one. Clips go to clips/*.wav and labels are
appended to clips/labels.csv, ready for `python3 experiment.py --data clips/`.

Labels (1-5 self-report):
  valence  : 1 = calm/relaxed   ... 5 = stressed/tense
  arousal  : 1 = sleepy/low energy ... 5 = energized/high energy
  emotion  : optional free word (happy/sad/angry/neutral...) -- a stretch feature
"""
import csv
import datetime
import os
import shutil
import subprocess

import config
import fourier
import vad

LABEL_FIELDS = ["path", "timestamp", "valence", "arousal", "emotion"]
CLIP_SECONDS = 3


def arecord_cmd(seconds, path, sample_rate=config.SAMPLE_RATE):
    """Build the arecord command for a mono 16-bit clip."""
    return [
        "arecord", "-q",
        "-f", "S16_LE",
        "-r", str(sample_rate),
        "-c", "1",
        "-d", str(seconds),
        path,
    ]


def record_clip(path, seconds=CLIP_SECONDS):
    """Record one clip to `path`. Raises if no recorder is available."""
    if shutil.which("arecord") is None:
        raise RuntimeError("arecord not found; install alsa-utils or record clips manually")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    subprocess.run(arecord_cmd(seconds, path), check=True)
    return path


def clamp_rating(value):
    """Parse a 1-5 rating, raising ValueError if out of range or non-numeric."""
    n = int(value)
    if not (config.LABEL_MIN <= n <= config.LABEL_MAX):
        raise ValueError(f"rating must be {int(config.LABEL_MIN)}-{int(config.LABEL_MAX)}")
    return n


def append_label(csv_path, path, timestamp, valence, arousal, emotion=""):
    """Append one labelled row, writing the header if the file is new."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "path": path, "timestamp": timestamp,
            "valence": valence, "arousal": arousal, "emotion": emotion,
        })


def _prompt_rating(name):
    while True:
        try:
            return clamp_rating(input(f"  {name} (1-5): ").strip())
        except ValueError as e:
            print(f"  ! {e}")


def main():
    print("Voice clip recorder. Speak naturally for ~3s per clip; rate your mood after.")
    print("Press Enter to record a clip, or type 'q' then Enter to finish.\n")
    n = 0
    while True:
        if input("[Enter]=record, q=quit > ").strip().lower() == "q":
            break
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        path = os.path.join(config.CLIPS_DIR, f"clip_{ts.replace(':', '-')}.wav")
        print(f"  recording {CLIP_SECONDS}s... speak now")
        try:
            record_clip(path, CLIP_SECONDS)
        except (RuntimeError, subprocess.CalledProcessError) as e:
            print(f"  ! recording failed: {e}")
            break
        # Skip the clip if no voice was detected (silence/noise) -- keeps data clean.
        if not vad.clip_has_voice(fourier.read_wav(path)):
            os.remove(path)
            print("  ! no voice detected -- clip discarded, try again\n")
            continue
        valence = _prompt_rating("valence  calm(1)->stressed(5)")
        arousal = _prompt_rating("arousal  sleepy(1)->energized(5)")
        emotion = input("  emotion word (optional): ").strip()
        append_label(config.LABELS_CSV, path, ts, valence, arousal, emotion)
        n += 1
        print(f"  saved clip {n}: {path}\n")
    print(f"\nDone. Recorded {n} clip(s) -> {config.LABELS_CSV}")
    if n >= 6:
        print("Run:  python3 experiment.py --data clips/")
    else:
        print("Record at least 6 clips across different moods before running the experiment.")


if __name__ == "__main__":
    main()
