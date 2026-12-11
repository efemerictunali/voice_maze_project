"""Accuracy, macro F1, confusion matrix, parameter count."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.game.commands import ALL_CLASSES


def ordered_labels(*label_lists) -> list[str]:
    present = set()
    for labels in label_lists:
        present.update(labels)
    known = [c for c in ALL_CLASSES if c in present]
    return known + sorted(present - set(known))


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    true_labels = ordered_labels(y_true)  # macro F1 over the classes in the test set
    all_labels = ordered_labels(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=true_labels, average="macro", zero_division=0)),
        "labels": all_labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=all_labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=true_labels, output_dict=True, zero_division=0),
    }


def plot_confusion_matrix(cm, labels: list[str], path: str, title: str = "", normalize: bool = True) -> None:
    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(1.0 * len(labels) + 2, 1.0 * len(labels) + 1.5))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    threshold = shown.max() / 2 if shown.size else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if shown[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def count_parameters(model) -> int | None:
    """Works if the wrapper has num_parameters() or holds a torch.nn.Module attribute."""
    if hasattr(model, "num_parameters") and callable(model.num_parameters):
        return int(model.num_parameters())
    try:
        import torch
    except ImportError:
        return None
    candidates = [model] + list(vars(model).values()) if hasattr(model, "__dict__") else [model]
    for obj in candidates:
        if isinstance(obj, torch.nn.Module):
            return int(sum(p.numel() for p in obj.parameters()))
    return None
