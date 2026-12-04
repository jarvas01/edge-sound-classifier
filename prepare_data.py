"""
prepare_data.py - build train/val/test sets of log-mel spectrograms.

Input  (data/raw/):
    ESC-50/            meta/esc50.csv + audio/*.wav
    speech_commands/   <word>/*.wav + validation_list.txt + testing_list.txt
    own/<class>/*.wav  my own iPhone recordings (optional, added when present)

Output (data/processed/):
    train.npz, val.npz, test.npz   X: (N, 1, 40, 98) float32 log-mels, y: (N,) labels
    config.json                    class names, feature settings, train mean/std

Pipeline: load audio -> 16 kHz mono -> cut into 1 s windows -> log-mel.
Splits are made per FILE (never per window), so windows cut from one
recording can never land in both train and test (that would be leakage).

Run:  python prepare_data.py
"""
import csv
import json
import random
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio

# ---------------------------------------------------------------------------
# Feature settings. THE APP MUST USE EXACTLY THESE VALUES.
# (train.py and convert.py import them from this file, so there is one copy.)
# ---------------------------------------------------------------------------
SR = 16000          # sample rate (Hz), mono
WIN = SR            # window length: 1 second = 16000 samples
HOP = SR // 2       # step between windows: 0.5 s (50% overlap -> more data)
N_FFT = 400         # 25 ms FFT frame
HOP_LENGTH = 160    # 10 ms between frames -> 98 frames per 1 s window
N_MELS = 40         # mel bands
F_MIN, F_MAX = 20, 8000
LOG_EPS = 1e-6      # added before log so log(0) never happens

CLASSES = ["speech", "clapping", "keyboard", "noise", "silence"]

# ESC-50 category -> my class. ESC-50 has no speech and no silence class.
ESC50_MAP = {
    "clapping": "clapping",
    "keyboard_typing": "keyboard",
    "rain": "noise",
    "wind": "noise",
    "vacuum_cleaner": "noise",
    "washing_machine": "noise",
    "engine": "noise",
    "airplane": "noise",
}

# Windows quieter than this (RMS, full scale = 1.0) are dropped from the
# non-silence classes. ESC-50 clips are padded with digital silence, and a
# silent window labelled "clapping" would teach the model the wrong thing.
SILENCE_RMS = 0.003

SPEECH_FILES = {"train": 900, "val": 200, "test": 200}    # Speech Commands files used
SYNTH_SILENCE = {"train": 600, "val": 150, "test": 150}   # generated silence windows
MAX_PER_CLASS = {"train": 1500, "val": 400, "test": 400}  # cap so no class dominates
SEED = 0

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
# center=False: no padding at the edges, frames = 1 + (16000 - 400) / 160 = 98.
_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS,
    f_min=F_MIN, f_max=F_MAX, center=False, power=2.0,
)


def log_mel(wave: torch.Tensor) -> torch.Tensor:
    """wave (..., 16000) in [-1, 1]  ->  log-mel (..., 40, 98)."""
    return torch.log(_mel(wave) + LOG_EPS)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def load_audio(path) -> np.ndarray:
    """Load any wav as float32 mono at 16 kHz (librosa resamples if needed)."""
    wave, _ = librosa.load(path, sr=SR, mono=True)
    return wave


def cut_windows(wave: np.ndarray):
    """Yield 1 s windows with 0.5 s hop. Short clips are zero-padded to 1 s."""
    if len(wave) < WIN:
        wave = np.pad(wave, (0, WIN - len(wave)))
    for start in range(0, len(wave) - WIN + 1, HOP):
        yield wave[start:start + WIN]


# windows[split][class] = list of 1 s waveforms
windows = {s: {c: [] for c in CLASSES} for s in ("train", "val", "test")}


def add_file(split, label, path, keep_quiet=False):
    """Cut one audio file into windows and store them under split/label."""
    for w in cut_windows(load_audio(path)):
        rms = float(np.sqrt(np.mean(w ** 2)))
        if rms < SILENCE_RMS and not keep_quiet:
            continue  # too quiet to really be this class
        windows[split][label].append(w.astype(np.float32))


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
def add_esc50():
    """ESC-50 ships with 5 folds that keep related clips together.
    Folds 1-3 -> train, fold 4 -> val, fold 5 -> test."""
    root = RAW / "ESC-50"
    if not root.exists():
        print("! data/raw/ESC-50 not found, skipping")
        return
    with open(root / "meta" / "esc50.csv") as f:
        for row in csv.DictReader(f):
            label = ESC50_MAP.get(row["category"])
            if label is None:
                continue
            fold = int(row["fold"])
            split = "train" if fold <= 3 else ("val" if fold == 4 else "test")
            add_file(split, label, root / "audio" / row["filename"])


def add_speech_commands():
    """Every Speech Commands clip is a 1 s spoken word -> class 'speech'.
    The dataset's own validation/testing lists keep each speaker in one split."""
    root = RAW / "speech_commands"
    if not root.exists():
        print("! data/raw/speech_commands not found, skipping")
        return
    val_set = set((root / "validation_list.txt").read_text().split())
    test_set = set((root / "testing_list.txt").read_text().split())

    files = [p for p in sorted(root.glob("*/*.wav")) if p.parent.name != "_background_noise_"]
    random.Random(SEED).shuffle(files)

    used = {"train": 0, "val": 0, "test": 0}
    for p in files:
        rel = f"{p.parent.name}/{p.name}"
        split = "val" if rel in val_set else ("test" if rel in test_set else "train")
        if used[split] < SPEECH_FILES[split]:
            add_file(split, "speech", p)
            used[split] += 1


def add_own_recordings():
    """My iPhone recordings: data/raw/own/<class>/*.wav.
    Split per file: out of every 5 files, 3 train / 1 val / 1 test."""
    for label in CLASSES:
        files = sorted((RAW / "own" / label).glob("*.wav"))
        for i, p in enumerate(files):
            split = ("train", "train", "train", "val", "test")[i % 5]
            # real recordings of a quiet room are allowed to be quiet
            add_file(split, label, p, keep_quiet=(label == "silence"))
        print(f"own/{label}: {len(files)} files")


def add_synthetic_silence():
    """No dataset has 'silence', so generate it: very faint random noise
    between -90 and -55 dBFS (like a mic's noise floor), and some pure zeros."""
    rng = np.random.default_rng(SEED)
    for split, n in SYNTH_SILENCE.items():
        for i in range(n):
            if i % 10 == 0:
                w = np.zeros(WIN)
            else:
                amplitude = 10 ** (rng.uniform(-90, -55) / 20)
                w = rng.normal(0, amplitude, WIN)
            windows[split]["silence"].append(w.astype(np.float32))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    add_esc50()
    add_speech_commands()
    add_own_recordings()
    add_synthetic_silence()

    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    stats = {}

    print(f"\n{'split':<6}" + "".join(f"{c:>10}" for c in CLASSES))
    for split in ("train", "val", "test"):
        X, y, counts = [], [], []
        for label_id, label in enumerate(CLASSES):
            waves = windows[split][label]
            if len(waves) > MAX_PER_CLASS[split]:
                waves = rng.sample(waves, MAX_PER_CLASS[split])
            counts.append(len(waves))
            if waves:
                feats = log_mel(torch.from_numpy(np.stack(waves)))  # (n, 40, 98)
                X.append(feats.unsqueeze(1).numpy())                # (n, 1, 40, 98)
                y += [label_id] * len(waves)
        X = np.concatenate(X).astype(np.float32)
        y = np.array(y, dtype=np.int64)
        np.savez_compressed(OUT / f"{split}.npz", X=X, y=y)
        print(f"{split:<6}" + "".join(f"{n:>10}" for n in counts) + f"   X={X.shape}")

        if split == "train":
            # One global mean/std from the training set. The same two numbers
            # are used at training time and inside the exported model.
            stats = {"mean": float(X.mean()), "std": float(X.std())}

    config = {
        "classes": CLASSES, "sample_rate": SR, "window_samples": WIN,
        "n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mels": N_MELS,
        "f_min": F_MIN, "f_max": F_MAX, "log_eps": LOG_EPS, **stats,
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    print(f"\nmean={stats['mean']:.3f} std={stats['std']:.3f}  ->  saved to {OUT}")


if __name__ == "__main__":
    main()
