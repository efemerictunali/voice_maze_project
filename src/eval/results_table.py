"""Collect results/eval_*.json into the final comparison table.

    python -m src.eval.results_table --out results

Writes results/results_table.md and results/results_table.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd

PREFERRED_ORDER = [
    "CNN (sadece Türkçe)",
    "CNN (İngilizce → Türkçe)",
    "AST (hazır)",
    "AST (Türkçe ince ayar)",
]


def fmt_params(n) -> str:
    if n is None or (isinstance(n, float) and pd.isna(n)):
        return "-"
    n = int(n)
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.1f} K"


def build_table(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(results_dir, "eval_*.json")):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        rows.append({
            "Model": r["name"],
            "Accuracy": r["accuracy"],
            "F1": r["macro_f1"],
            "Parametre": r["params"],
            "Gecikme (ms)": r["latency_ms_median"],
            "n": r["n_samples"],
        })
    df = pd.DataFrame(rows, columns=["Model", "Accuracy", "F1", "Parametre", "Gecikme (ms)", "n"])
    order = {name: i for i, name in enumerate(PREFERRED_ORDER)}
    df["_o"] = df["Model"].map(lambda m: order.get(m, len(order)))
    return df.sort_values(["_o", "Model"]).drop(columns="_o").reset_index(drop=True)


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| Model | Accuracy | F1 | Parametre | Gecikme (ms) | n |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['Model']} | {r['Accuracy']:.3f} | {r['F1']:.3f} | {fmt_params(r['Parametre'])} "
                     f"| {r['Gecikme (ms)']:.1f} | {int(r['n'])} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    args = p.parse_args()
    df = build_table(args.out)
    if df.empty:
        raise SystemExit(f"No eval_*.json found in {args.out}. Run src.eval.evaluate first.")
    md = to_markdown(df)
    with open(os.path.join(args.out, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    df.to_csv(os.path.join(args.out, "results_table.csv"), index=False)
    print(md)


if __name__ == "__main__":
    main()
