from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

MetricsRow = Tuple[str, float, float, float, float, float, float]


@dataclass
class Meter:
    total: float = 0.0
    n: int = 0

    def update(self, value: float, k: int = 1) -> None:
        self.total += float(value) * int(k)
        self.n += int(k)

    @property
    def avg(self) -> float:
        return self.total / max(1, self.n)


def accuracy_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    pred = logits.argmax(axis=1)
    return float((pred == labels).mean())


def binary_auc_from_logits(logits: np.ndarray, labels: np.ndarray) -> float | None:
    """
    Returns ROC-AUC for binary classification if sklearn is available.
    logits: (N, 2)
    labels: (N,)
    """
    try:
        from sklearn.metrics import roc_auc_score
    except Exception:
        return None

    probs = softmax(logits, axis=-1)[:, 1]
    try:
        return float(roc_auc_score(labels, probs))
    except Exception:
        return None


def precision_recall_f1_from_logits(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float]:
    """Binary classification: precision, recall, F1 from logits (N,2) and labels (N,)."""
    pred = (logits.argmax(axis=1) == 1).astype(np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    tp = ((pred == 1) & (labels == 1)).sum()
    fp = ((pred == 1) & (labels == 0)).sum()
    fn = ((pred == 0) & (labels == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return float(precision), float(recall), float(f1)


def print_metrics_table(
    rows: List[Tuple[str, float, float, float, float, float, float]],
    col_names: Tuple[str, ...] = ("Branch", "Accuracy", "Precision", "Recall", "F1", "Loss", "AUC"),
) -> None:
    """Print a compact metrics table. rows: [(model_type, acc, precision, recall, f1, loss, auc), ...]"""
    widths = [max(len(col_names[i]), 10) for i in range(len(col_names))]
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if j == 0:
                widths[j] = max(widths[j], len(str(v)))
            else:
                widths[j] = max(widths[j], len(f"{v:.4f}"))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = "|" + "|".join(f" {{:<{w}}} " for w in widths) + "|"
    print(sep)
    print(fmt.format(*col_names))
    print(sep)
    for row in rows:
        cells = [row[0]] + [f"{x:.4f}" for x in row[1:]]
        print(fmt.format(*cells))
    print(sep)


def write_eval_metrics_csv(path: str | Path, rows: List[MetricsRow], meta: Dict[str, Any]) -> Path:
    """
    Write evaluation metrics to CSV (UTF-8 BOM for Excel). One row per branch; meta columns repeated.
    meta may include: eval_mode, data_root, fake_technique, n_test, ckpt_path, backbone, freq_mode,
    val_auc_multi_train_best (optional best val AUC from training).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "eval_mode",
        "data_root",
        "fake_technique",
        "n_test",
        "ckpt_path",
        "backbone",
        "freq_mode",
        "val_auc_multi_train_best",
        "branch",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "loss",
        "auc",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            name, acc, prec, rec, f1, loss, auc = r
            w.writerow(
                {
                    "eval_mode": meta.get("eval_mode", ""),
                    "data_root": meta.get("data_root", ""),
                    "fake_technique": meta.get("fake_technique", ""),
                    "n_test": meta.get("n_test", ""),
                    "ckpt_path": meta.get("ckpt_path", ""),
                    "backbone": meta.get("backbone", ""),
                    "freq_mode": meta.get("freq_mode", ""),
                    "val_auc_multi_train_best": meta.get("val_auc_multi_train_best", ""),
                    "branch": name,
                    "accuracy": round(float(acc), 6),
                    "precision": round(float(prec), 6),
                    "recall": round(float(rec), 6),
                    "f1": round(float(f1), 6),
                    "loss": round(float(loss), 6),
                    "auc": round(float(auc), 6),
                }
            )
    return path


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)
