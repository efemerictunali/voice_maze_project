"""Summarize the mini user test (voice vs keyboard on the same maze).

The game appends a row to results/user_test.csv on every win. Run each
participant twice on the same seed, e.g.:
    python -m src.game.main --seed 7 --difficulty 2 --player Ayse --mode klavye
    python -m src.game.main --seed 7 --difficulty 2 --player Ayse --mode ses --listener ...

    python -m src.eval.user_test_summary --log results/user_test.csv
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="results/user_test.csv")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    df = pd.read_csv(args.log)
    # keep the first completed run per (player, mode, seed)
    df = df.sort_values("timestamp").drop_duplicates(["player", "mode", "seed"], keep="first")

    summary = df.groupby("mode").agg(
        kisi=("player", "nunique"),
        sure_ort=("time_sec", "mean"),
        sure_std=("time_sec", "std"),
        adim_ort=("steps", "mean"),
        duvar_ort=("wall_hits", "mean"),
        komut_ort=("commands", "mean"),
    ).round(2)
    print(summary.to_string())
    summary.to_csv(os.path.join(args.out, "user_test_summary.csv"))

    pivot = df.pivot_table(index="player", columns="mode", values="time_sec", aggfunc="first")
    ax = pivot.plot(kind="bar", figsize=(7, 4))
    ax.set_ylabel("Süre (sn)")
    ax.set_xlabel("Katılımcı")
    ax.set_title("Aynı labirent: sesle ve klavyeyle çözüm süresi")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "user_test_plot.png"), dpi=150)
    print(f"\nSaved {args.out}/user_test_summary.csv and {args.out}/user_test_plot.png")


if __name__ == "__main__":
    main()
