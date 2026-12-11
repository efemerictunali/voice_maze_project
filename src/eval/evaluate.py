"""Evaluate one model on the (Turkish) test split of the manifest.

    python -m src.eval.evaluate --model src.eval.dummy_models:RandomModel \
        --name "Rastgele (kontrol)" --manifest data/manifest.csv --split test

Outputs in --out (default results/):
    eval_<slug>.json          accuracy, macro F1, params, latency, per-class report
    eval_<slug>_preds.csv     one row per test clip (for error analysis)
    eval_<slug>_cm.png        normalized confusion matrix

Model labels are mapped to the Turkish class names (e.g. the English AST's
"left" -> "sol", any other word -> "_bilinmeyen_") so that every model is
scored on the same label set.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

from src.game.commands import normalize_label
from src.game.model_loader import load_object

from .audio_io import load_audio, read_manifest
from .metrics import compute_metrics, count_parameters, plot_confusion_matrix


def slugify(name: str) -> str:
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return re.sub(r"[^a-z0-9]+", "_", name.translate(table).lower()).strip("_")


def run_predictions(model, audios: list[np.ndarray], warmup: int = 3):
    for audio in audios[:warmup]:  # first calls are slow (lazy init, caches)
        model.predict(audio)
    labels, confs, latencies = [], [], []
    for audio in audios:
        t0 = time.perf_counter()
        label, conf = model.predict(audio)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        labels.append(normalize_label(label))
        confs.append(float(conf))
    return labels, confs, latencies


def evaluate(model, df: pd.DataFrame, name: str, out_dir: str = "results", audios=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    slug = slugify(name)
    if audios is None:
        audios = [load_audio(p) for p in df["path"]]
    y_true = [normalize_label(l) for l in df["label"]]
    y_pred, confs, lat = run_predictions(model, audios)
    metrics = compute_metrics(y_true, y_pred)

    preds = df.copy()
    preds["true"] = y_true
    preds["pred"] = y_pred
    preds["confidence"] = confs
    preds["latency_ms"] = lat
    preds.to_csv(os.path.join(out_dir, f"eval_{slug}_preds.csv"), index=False)

    per_source = preds.assign(ok=preds["true"] == preds["pred"]).groupby("source")["ok"].mean().to_dict()
    result = {
        "name": name,
        "n_samples": len(df),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "params": count_parameters(model),
        "latency_ms_mean": float(np.mean(lat)),
        "latency_ms_median": float(np.median(lat)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "accuracy_per_source": {k: float(v) for k, v in per_source.items()},
        "labels": metrics["labels"],
        "confusion_matrix": metrics["confusion_matrix"],
        "report": metrics["report"],
    }
    with open(os.path.join(out_dir, f"eval_{slug}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    plot_confusion_matrix(
        metrics["confusion_matrix"], metrics["labels"], os.path.join(out_dir, f"eval_{slug}_cm.png"),
        title=f"{name}  (acc={metrics['accuracy']:.3f}, F1={metrics['macro_f1']:.3f})",
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="module:factory with predict(audio)")
    p.add_argument("--name", required=True, help='row name in the table, e.g. "CNN (sadece Türkçe)"')
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--split", default="test")
    p.add_argument("--audio-root", default=None, help="base dir for relative paths (default: manifest dir)")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    df = read_manifest(args.manifest, args.split, args.audio_root)
    if df.empty:
        raise SystemExit(f"No rows with split == {args.split!r} in {args.manifest}")
    model = load_object(args.model)
    r = evaluate(model, df, args.name, args.out)
    print(f"{r['name']}: n={r['n_samples']} acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
          f"params={r['params']} latency(median)={r['latency_ms_median']:.1f} ms")


if __name__ == "__main__":
    main()
