"""Load audio in the team format: 16 kHz, mono, float32, exactly 16000 samples."""
from __future__ import annotations

import os
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
NUM_SAMPLES = 16000
MANIFEST_COLUMNS = ["path", "label", "speaker_id", "source", "split"]


def fix_length(audio: np.ndarray, n: int = NUM_SAMPLES) -> np.ndarray:
    """Pad with zeros at the end / crop the end so the clip is exactly n samples."""
    if len(audio) >= n:
        return audio[:n]
    return np.pad(audio, (0, n - len(audio)))


def load_audio(path: str) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g)
    return fix_length(audio.astype(np.float32))


def read_manifest(manifest_path: str, split: str | None = "test", audio_root: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(manifest_path)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    base = audio_root or os.path.dirname(os.path.abspath(manifest_path))

    def resolve(p: str) -> str:
        if os.path.isabs(p) or os.path.exists(p):
            return p
        return os.path.join(base, p)

    df["path"] = df["path"].map(resolve)
    return df
