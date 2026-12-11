from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.audio.features import extract_log_mel, load_audio_1s, prepare_audio_1s
from src.audio.labels import SAMPLE_RATE, label_to_index

AudioTransform = Callable[[np.ndarray, int], np.ndarray]


class SpeechCommandDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset reading manifest CSV with columns: path, label, speaker_id, source, split."""

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str | None = None,
        base_dir: str | Path | None = None,
        audio_transform: AudioTransform | None = None,
    ) -> None:
        csv_path = Path(manifest_csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        required_cols = {"path", "label", "speaker_id", "source", "split"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Manifest CSV missing required columns: {sorted(missing)}")

        if split is not None:
            df = df[df["split"] == split].copy()

        self.df = df.reset_index(drop=True)
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.audio_transform = audio_transform

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() or self.base_dir is None:
            return p
        return self.base_dir / p

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        audio_path = self._resolve_path(str(row["path"]))
        label_str = str(row["label"])
        target = label_to_index(label_str)

        audio_1s = load_audio_1s(audio_path)
        if self.audio_transform is not None:
            audio_1s = self.audio_transform(audio_1s, SAMPLE_RATE)
            audio_1s = prepare_audio_1s(audio_1s, orig_sr=SAMPLE_RATE)

        log_mel = extract_log_mel(audio_1s, orig_sr=SAMPLE_RATE)
        # Shape: (1, n_mels, time_frames) -> ready for Conv2d / AST pipelines
        spec_tensor = torch.from_numpy(log_mel).unsqueeze(0).to(torch.float32)
        return spec_tensor, target


def create_dataloader(
    manifest_csv: str | Path,
    split: str | None = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    base_dir: str | Path | None = None,
    audio_transform: AudioTransform | None = None,
    sampler: torch.utils.data.Sampler | None = None,
) -> tuple[SpeechCommandDataset, DataLoader]:
    """Create dataset and DataLoader cleanly."""
    dataset = SpeechCommandDataset(
        manifest_csv=manifest_csv,
        split=split,
        base_dir=base_dir,
        audio_transform=audio_transform,
    )
    use_shuffle = shuffle if sampler is None else False
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        sampler=sampler,
        num_workers=num_workers,
    )
    return dataset, loader


if __name__ == "__main__":
    import tempfile
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        wav_a = tmp_path / "sample_a.wav"
        wav_b = tmp_path / "sample_b.wav"

        rng = np.random.default_rng(123)
        sf.write(str(wav_a), 0.1 * rng.standard_normal(16000).astype(np.float32), 16000)
        sf.write(str(wav_b), 0.05 * rng.standard_normal(16000).astype(np.float32), 16000)

        manifest_file = tmp_path / "manifest.csv"
        pd.DataFrame(
            [
                {
                    "path": str(wav_a),
                    "label": "sola",
                    "speaker_id": "spk_01",
                    "source": "synth_test",
                    "split": "train",
                },
                {
                    "path": str(wav_b),
                    "label": "dur",
                    "speaker_id": "spk_02",
                    "source": "synth_test",
                    "split": "train",
                },
            ]
        ).to_csv(manifest_file, index=False)

        ds, loader = create_dataloader(manifest_file, split="train", batch_size=2, shuffle=False)
        batch_x, batch_y = next(iter(loader))
        print("Dataset uzunlugu:", len(ds))
        print("Batch X boyutu:", batch_x.shape, batch_x.dtype)
        print("Batch Y:", batch_y, batch_y.dtype)