"""Accuracy vs. noise level (SNR) for one or more models.

    python -m src.eval.noise_eval --manifest data/manifest.csv \
        --model "CNN (İngilizce → Türkçe)=src.models.scratch.xxx:load_model" \
        --model "AST (Türkçe ince ayar)=src.models.pretrained.xxx:load_model" \
        --noise-dir data/noise --snrs clean,20,10,5,0,-5

Two ways to get noisy clips:
1) Person 2's pre-mixed test sets (preferred, same clips for the whole team):
       --noisy-manifest 20=data/manifests/manifest_test_snr_20db.csv \
       --noisy-manifest 10=data/manifests/manifest_test_snr_10db.csv \
       --noisy-manifest 5=data/manifests/manifest_test_snr_5db.csv
   The clean level comes from --manifest (split test).
2) Mixed here: noise from the .wav files in --noise-dir, or white noise without
   it, at the levels in --snrs.
Writes results/noise_results.csv and results/noise_plot.png.
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.game.commands import normalize_label
from src.game.model_loader import load_object

from .audio_io import NUM_SAMPLES, load_audio, read_manifest
from .metrics import compute_metrics


def load_noises(noise_dir: str | None) -> list[np.ndarray]:
    if not noise_dir:
        return []
    noises = []
    for path in sorted(glob.glob(os.path.join(noise_dir, "**", "*.wav"), recursive=True)):
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr == 16000:
            noises.append(data.mean(axis=1))
    if not noises:
        raise SystemExit(f"No 16 kHz .wav files found in {noise_dir}")
    return noises


def mix_at_snr(clean: np.ndarray, snr_db: float, rng: np.random.Generator, noises: list[np.ndarray]) -> np.ndarray:
    if noises:
        noise = noises[rng.integers(len(noises))]
        if len(noise) < NUM_SAMPLES:
            noise = np.tile(noise, NUM_SAMPLES // len(noise) + 1)
        start = rng.integers(0, len(noise) - NUM_SAMPLES + 1)
        noise = noise[start:start + NUM_SAMPLES]
    else:
        noise = rng.standard_normal(NUM_SAMPLES).astype(np.float32)
    p_clean = max(float(np.mean(clean ** 2)), 1e-6)  # floor: silence clips still get noise
    p_noise = max(float(np.mean(noise ** 2)), 1e-12)
    scale = np.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    mixed = clean + scale * noise
    peak = np.max(np.abs(mixed))
    return (mixed / peak if peak > 1.0 else mixed).astype(np.float32)


def parse_snrs(text: str) -> list[float | None]:
    return [None if s.strip().lower() == "clean" else float(s) for s in text.split(",")]


def plot_noise(df: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in df.groupby("model", sort=False):
        noisy = g[g["snr_db"].notna()].sort_values("snr_db", ascending=False)
        line, = ax.plot(noisy["snr_db"], noisy["accuracy"], marker="o", label=name)
        clean = g[g["snr_db"].isna()]
        if not clean.empty:
            ax.axhline(clean["accuracy"].iloc[0], color=line.get_color(), ls=":", lw=1)
    ax.invert_xaxis()
    ax.set_xlabel("SNR (dB)  →  daha gürültülü")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Gürültü seviyesine göre başarı (noktalı çizgi: temiz)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help='"Name=module:factory", repeatable')
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--split", default="test")
    p.add_argument("--audio-root", default=None)
    p.add_argument("--noise-dir", default=None)
    p.add_argument("--snrs", default="clean,20,10,5,0,-5")
    p.add_argument("--noisy-manifest", action="append", default=[],
                   help='"SNR=path.csv" of a pre-mixed test set, repeatable (overrides --snrs/--noise-dir)')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = read_manifest(args.manifest, args.split, args.audio_root)
    clean_audios = [load_audio(path) for path in df["path"]]
    y_true = [normalize_label(l) for l in df["label"]]
    noisy_sets = {None: clean_audios}
    labels_per_set = {None: y_true}
    if args.noisy_manifest:
        for spec in args.noisy_manifest:
            snr_text, path = spec.split("=", 1)
            nd = read_manifest(path, args.split, args.audio_root)
            noisy_sets[float(snr_text)] = [load_audio(p) for p in nd["path"]]
            labels_per_set[float(snr_text)] = [normalize_label(l) for l in nd["label"]]
        snrs = [None] + sorted((k for k in noisy_sets if k is not None), reverse=True)
    else:
        noises = load_noises(args.noise_dir)
        snrs = parse_snrs(args.snrs)
        # same noisy clips for every model (fixed seed per SNR level)
        for i, snr in enumerate(snrs):
            if snr is None:
                continue
            rng = np.random.default_rng(args.seed + i)
            noisy_sets[snr] = [mix_at_snr(a, snr, rng, noises) for a in clean_audios]
            labels_per_set[snr] = y_true

    rows = []
    for spec in args.model:
        name, model_spec = spec.split("=", 1)
        model = load_object(model_spec)
        for snr in snrs:
            y_pred = [normalize_label(model.predict(a)[0]) for a in noisy_sets[snr]]
            m = compute_metrics(labels_per_set[snr], y_pred)
            rows.append({"model": name, "snr_db": snr, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            print(f"{name:30s} SNR={'clean' if snr is None else snr:>6}  acc={m['accuracy']:.3f}  F1={m['macro_f1']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "noise_results.csv"), index=False)
    plot_noise(res, os.path.join(args.out, "noise_plot.png"))


if __name__ == "__main__":
    main()
