"""Summarize the end-to-end latency log written by the game (--latency-log).

    python -m src.game.main --model <module:factory> --mic --latency-log results/latency.csv
    python -m src.eval.latency_summary --log results/latency.csv

Only accepted commands (the ones that moved the object) have total_ms.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    acc = df[df["accepted"].astype(str) == "True"].copy()
    cols = ["capture_ms", "predict_ms", "queue_ms", "total_ms"]
    for c in cols:
        acc[c] = pd.to_numeric(acc[c], errors="coerce")
    stats = acc[cols].agg(["count", "mean", "median", lambda s: s.quantile(0.95)])
    stats.index = ["n", "ortalama", "medyan", "p95"]
    return stats.round(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="results/latency.csv")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if not os.path.exists(args.log):
        raise SystemExit(
            f"{args.log} bulunamadı. Önce oyunu --latency-log {args.log} ile çalıştırıp "
            "birkaç sesli komut ver, sonra bu komutu tekrar çalıştır."
        )
    df = pd.read_csv(args.log)
    stats = summarize(df)
    n_all, n_acc = len(df), int(stats.loc["n", "total_ms"])
    print(f"Toplam tespit: {n_all}, kabul edilen komut: {n_acc}\n")
    print(stats.to_string())
    stats.to_csv(os.path.join(args.out, "latency_summary.csv"))
    print(f"\nSaved {args.out}/latency_summary.csv")


if __name__ == "__main__":
    main()
