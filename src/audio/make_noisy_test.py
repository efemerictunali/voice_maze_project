from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import argparse
import numpy as np
import pandas as pd
import soundfile as sf

from src.audio.augment import add_noise_at_snr, load_noise_bank
from src.audio.features import fix_length_1s, load_audio_1s
from src.audio.labels import NUM_SAMPLES, SAMPLE_RATE


def generate_noisy_test_sets(
    manifest_csv: str | Path,
    base_dir: str | Path = ".",
    output_audio_dir: str | Path = "data/processed/noisy_test",
    output_manifest_dir: str | Path = "data/manifests",
    snr_levels_db: tuple[float, ...] = (20.0, 10.0, 5.0),
    noise_dir: str | Path | None = None,
    seed: int = 42,
) -> list[Path]:
    """Create noisy test audio folders and manifest CSVs at specified SNR levels."""
    df = pd.read_csv(manifest_csv)
    if "split" in df.columns:
        test_df = df[df["split"].astype(str).str.strip() == "test"].reset_index(drop=True)
    else:
        test_df = df.reset_index(drop=True)

    if test_df.empty:
        raise ValueError("No test rows found in manifest.")

    base = Path(base_dir)
    out_audio_root = Path(output_audio_dir)
    out_manifest_root = Path(output_manifest_dir)
    out_manifest_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    noise_bank: list[np.ndarray] = []
    if noise_dir is not None and Path(noise_dir).exists():
        noise_files = sorted(Path(noise_dir).rglob("*.wav"))
        if noise_files:
            noise_bank = load_noise_bank(noise_files)

    created_manifests: list[Path] = []
    for snr in snr_levels_db:
        snr_tag = f"snr_{int(snr)}db"
        snr_folder = out_audio_root / snr_tag
        snr_folder.mkdir(parents=True, exist_ok=True)

        rows = []
        for idx, row in test_df.iterrows():
            rel_path = Path(str(row["path"]).strip())
            src_path = rel_path if rel_path.is_absolute() else (base / rel_path)
            clean_wav = load_audio_1s(src_path)

            if noise_bank:
                noise_clip = noise_bank[int(rng.integers(0, len(noise_bank)))]
            else:
                noise_clip = rng.standard_normal(NUM_SAMPLES).astype(np.float32) * 0.02

            noisy_wav = add_noise_at_snr(clean_wav, noise_clip, snr_db=float(snr), rng=rng)
            noisy_wav = fix_length_1s(noisy_wav, num_samples=NUM_SAMPLES)

            out_wav_path = snr_folder / f"{idx:05d}_{src_path.name}"
            sf.write(str(out_wav_path), noisy_wav, SAMPLE_RATE, subtype="PCM_16")

            new_row = row.to_dict()
            new_row["path"] = str(out_wav_path.as_posix())
            new_row["snr_db"] = float(snr)
            rows.append(new_row)

        out_csv = out_manifest_root / f"manifest_test_{snr_tag}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        created_manifests.append(out_csv)
        print(f"Created {out_csv} ({len(rows)} samples)")

    return created_manifests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate noisy test sets at 20, 10, 5 dB SNR.")
    parser.add_argument("--manifest", default="data/manifests/manifest_tr_public.csv")
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--noise-dir", default=None)
    args = parser.parse_args()
    generate_noisy_test_sets(
        manifest_csv=args.manifest,
        base_dir=args.base_dir,
        noise_dir=args.noise_dir,
    )