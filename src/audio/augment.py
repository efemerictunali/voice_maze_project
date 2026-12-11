from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import WeightedRandomSampler

from src.audio.features import fix_length_1s, prepare_audio_1s
from src.audio.labels import NUM_SAMPLES, SAMPLE_RATE


def time_shift(
    audio: np.ndarray,
    max_shift_sec: float = 0.1,
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shift waveform left/right by up to max_shift_sec, zero-padding vacated edge."""
    gen = rng if rng is not None else np.random.default_rng()
    fixed = fix_length_1s(audio, num_samples=NUM_SAMPLES)
    max_shift_samples = max(0, int(round(max_shift_sec * sample_rate)))
    if max_shift_samples == 0:
        return fixed
    shift = int(gen.integers(-max_shift_samples, max_shift_samples + 1))
    out = np.zeros_like(fixed, dtype=np.float32)
    if shift > 0:
        out[shift:] = fixed[: NUM_SAMPLES - shift]
    elif shift < 0:
        out[: NUM_SAMPLES + shift] = fixed[-shift:]
    else:
        out[:] = fixed
    return out


def random_gain(
    audio: np.ndarray,
    min_gain_db: float = -6.0,
    max_gain_db: float = 6.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply random gain in dB while keeping values bounded within [-1.0, 1.0]."""
    gen = rng if rng is not None else np.random.default_rng()
    fixed = fix_length_1s(audio, num_samples=NUM_SAMPLES)
    gain_db = float(gen.uniform(min_gain_db, max_gain_db))
    scale = float(10.0 ** (gain_db / 20.0))
    scaled = np.clip(fixed * scale, -1.0, 1.0).astype(np.float32, copy=False)
    return scaled


def _compute_rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64)) + 1e-12))


def add_noise_at_snr(
    audio: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    orig_sr: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix noise into audio at a target Signal-to-Noise Ratio (SNR in dB)."""
    gen = rng if rng is not None else np.random.default_rng()
    clean = fix_length_1s(audio, num_samples=NUM_SAMPLES)
    noise_1s = prepare_audio_1s(noise, orig_sr=orig_sr)

    # If noise is longer than 1s, pick a random 1s window
    noise_arr = np.asarray(noise_1s, dtype=np.float32)
    if noise_arr.shape[0] > NUM_SAMPLES:
        start = int(gen.integers(0, noise_arr.shape[0] - NUM_SAMPLES + 1))
        noise_arr = noise_arr[start : start + NUM_SAMPLES]
    else:
        noise_arr = fix_length_1s(noise_arr, num_samples=NUM_SAMPLES)

    sig_rms = _compute_rms(clean)
    noise_rms = _compute_rms(noise_arr)
    if sig_rms <= 1e-12 or noise_rms <= 1e-12:
        return clean

    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_arr * (target_noise_rms / noise_rms)
    mixed = np.clip(clean + scaled_noise, -1.0, 1.0).astype(np.float32, copy=False)
    return mixed


def load_noise_bank(noise_files: list[str | Path]) -> list[np.ndarray]:
    """Load background noise files as 16 kHz mono float32 arrays."""
    bank: list[np.ndarray] = []
    for p in noise_files:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"Noise file not found: {path}")
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        bank.append(prepare_audio_1s(wav, orig_sr=int(sr)))
    return bank


def build_train_augment(
    noise_bank: list[np.ndarray] | None = None,
    shift_prob: float = 0.7,
    gain_prob: float = 0.7,
    noise_prob: float = 0.5,
    snr_range_db: tuple[float, float] = (5.0, 20.0),
    max_shift_sec: float = 0.1,
    gain_range_db: tuple[float, float] = (-6.0, 6.0),
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Build stochastic waveform augmentation callable compatible with SpeechCommandDataset."""
    rng = np.random.default_rng()

    def _augment(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        out = fix_length_1s(audio, num_samples=NUM_SAMPLES)

        if rng.random() < shift_prob:
            out = time_shift(
                out,
                max_shift_sec=max_shift_sec,
                sample_rate=sample_rate,
                rng=rng,
            )

        if rng.random() < gain_prob:
            out = random_gain(
                out,
                min_gain_db=gain_range_db[0],
                max_gain_db=gain_range_db[1],
                rng=rng,
            )

        if noise_bank and (rng.random() < noise_prob):
            noise_clip = noise_bank[int(rng.integers(0, len(noise_bank)))]
            snr_val = float(rng.uniform(snr_range_db[0], snr_range_db[1]))
            out = add_noise_at_snr(
                out,
                noise=noise_clip,
                snr_db=snr_val,
                orig_sr=sample_rate,
                rng=rng,
            )

        return out

    return _augment


def create_weighted_sampler(
    labels: list[int] | np.ndarray | torch.Tensor,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    """Create class-balanced WeightedRandomSampler for imbalanced training splits."""
    if isinstance(labels, torch.Tensor):
        label_arr = labels.detach().cpu().numpy().astype(np.int64)
    else:
        label_arr = np.asarray(labels, dtype=np.int64)

    if label_arr.size == 0:
        raise ValueError("Cannot create WeightedRandomSampler from empty labels.")

    class_counts = np.bincount(label_arr)
    sample_weights = np.zeros(label_arr.shape[0], dtype=np.float64)
    for idx, cls_idx in enumerate(label_arr):
        count = class_counts[cls_idx]
        sample_weights[idx] = 1.0 / max(int(count), 1)

    total = len(sample_weights) if num_samples is None else int(num_samples)
    weights_tensor = torch.from_numpy(sample_weights)
    return WeightedRandomSampler(weights=weights_tensor, num_samples=total, replacement=True)


if __name__ == "__main__":
    t = np.linspace(0.0, 1.0, NUM_SAMPLES, endpoint=False, dtype=np.float32)
    clean_sig = 0.2 * np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32)
    rng_test = np.random.default_rng(7)
    white_noise = rng_test.standard_normal(NUM_SAMPLES).astype(np.float32)

    shifted = time_shift(clean_sig, max_shift_sec=0.1, rng=rng_test)
    gained = random_gain(clean_sig, min_gain_db=-6.0, max_gain_db=6.0, rng=rng_test)
    noisy_10db = add_noise_at_snr(clean_sig, white_noise, snr_db=10.0, rng=rng_test)

    aug_fn = build_train_augment(noise_bank=[white_noise])
    aug_out = aug_fn(clean_sig, SAMPLE_RATE)

    sampler = create_weighted_sampler([0, 0, 0, 0, 1])
    print("Shifted shape/dtype:", shifted.shape, shifted.dtype)
    print("Gained shape/dtype:", gained.shape, gained.dtype)
    print("Noisy 10dB shape/dtype:", noisy_10db.shape, noisy_10db.dtype)
    print("Aug pipeline shape/dtype:", aug_out.shape, aug_out.dtype)
    print("Sampler num_samples:", sampler.num_samples)