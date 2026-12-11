from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

from src.audio.labels import (
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    NUM_SAMPLES,
    SAMPLE_RATE,
    WIN_LENGTH,
)

_MEL_SPECTROGRAM = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    power=2.0,
)
_AMPLITUDE_TO_DB = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)


def _to_mono_1d(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel or arbitrary shape audio to a 1D float32 array."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        # Handle (samples, channels) or (channels, samples) cleanly
        if arr.shape[0] <= 8 and arr.shape[-1] > arr.shape[0]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=-1)
    return np.squeeze(arr).astype(np.float32, copy=False)


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample 1D float32 audio to 16000 Hz if needed."""
    mono = _to_mono_1d(audio)
    if orig_sr == SAMPLE_RATE:
        return mono
    if orig_sr <= 0:
        raise ValueError(f"Invalid sample rate: {orig_sr}")
    resampled = librosa.resample(mono, orig_sr=orig_sr, target_sr=SAMPLE_RATE)
    return np.asarray(resampled, dtype=np.float32)


def fix_length_1s(audio: np.ndarray, num_samples: int = NUM_SAMPLES) -> np.ndarray:
    """Pad with zeros or crop to exact length (default 16000 samples = 1.0s)."""
    mono = _to_mono_1d(audio)
    current_len = mono.shape[0]
    if current_len == num_samples:
        return mono.copy()
    if current_len > num_samples:
        return mono[:num_samples].copy()
    padded = np.zeros(num_samples, dtype=np.float32)
    padded[:current_len] = mono
    return padded


def prepare_audio_1s(audio: np.ndarray, orig_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Convert to 16 kHz mono float32 and fix length to exactly 1.0s (16000 samples)."""
    mono_16k = resample_to_16k(audio, orig_sr=orig_sr)
    return fix_length_1s(mono_16k, num_samples=NUM_SAMPLES)


def load_audio_1s(file_path: str | Path) -> np.ndarray:
    """Load an audio file from disk and return 16 kHz mono float32 of exact length 1.0s."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return prepare_audio_1s(audio, orig_sr=int(sr))


def normalize_spectrogram(spec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Zero-mean unit-variance normalization per spectrogram."""
    arr = np.asarray(spec, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    normed = (arr - mean) / (std + eps)
    return normed.astype(np.float32, copy=False)


def extract_log_mel(audio: np.ndarray, orig_sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Shared feature extractor for both training and live inference.
    Returns float32 log-Mel spectrogram with shape (40, T).
    """
    audio_1s = prepare_audio_1s(audio, orig_sr=orig_sr)
    tensor_1d = torch.from_numpy(audio_1s)
    mel = _MEL_SPECTROGRAM(tensor_1d)
    log_mel = _AMPLITUDE_TO_DB(mel).numpy().astype(np.float32)
    return normalize_spectrogram(log_mel)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    dummy_tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(8000) / 8000.0).astype(np.float32)
    feat_from_short = extract_log_mel(dummy_tone, orig_sr=8000)
    noise_2s = rng.normal(0, 0.01, size=32000).astype(np.float32)
    feat_from_long = extract_log_mel(noise_2s, orig_sr=16000)
    print("Kisa 8kHz -> log-Mel boyutu:", feat_from_short.shape, feat_from_short.dtype)
    print("Uzun 16kHz -> log-Mel boyutu:", feat_from_long.shape, feat_from_long.dtype)