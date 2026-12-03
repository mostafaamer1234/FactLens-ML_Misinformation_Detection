"""Evaluation metrics. FAKE (1) is the positive class throughout.

* accuracy, precision, recall, F1 for FAKE, and macro-F1 (mean of the FAKE and REAL F1,
  so a model that always says one class scores badly);
* ROC-AUC (ranking quality over all thresholds) and PR-AUC (average precision, more
  informative than ROC-AUC when positives are rare);
* calibration: Brier score (mean squared error of the probability), log loss, expected
  calibration error (ECE) and a reliability table (predicted vs observed rate per bin);
* bootstrap confidence intervals, so small differences are not over-read.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def reliability_table(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            rows.append({
                "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                "count": int(mask.sum()),
                "mean_predicted": round(float(prob[mask].mean()), 4),
                "observed_fake_rate": round(float(y_true[mask].mean()), 4),
            })
    return rows


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    rows = reliability_table(y_true, prob, n_bins)
    n = len(prob)
    return float(sum(r["count"] / n * abs(r["mean_predicted"] - r["observed_fake_rate"]) for r in rows))


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    """All headline metrics from P(FAKE). Hard 0/1 inputs (rules) are accepted too."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    out = {
        "n": int(len(y_true)),
        "fake_prevalence": round(float(y_true.mean()), 4),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, prob)) if both_classes else float("nan"),
        "brier": float(brier_score_loss(y_true, prob)),
        "log_loss": float(log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "ece": expected_calibration_error(y_true, prob),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return out


def bootstrap_ci(y_true: np.ndarray, prob: np.ndarray, metrics: tuple[str, ...] = ("f1", "macro_f1", "roc_auc"),
                 n_boot: int = 500, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI for selected metrics (resampling test documents)."""
    rng = np.random.default_rng(seed)
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = classification_metrics(y_true[idx], prob[idx])
        for k in metrics:
            samples[k].append(m[k])
    return {
        k: [round(float(np.quantile(v, alpha / 2)), 4), round(float(np.quantile(v, 1 - alpha / 2)), 4)]
        for k, v in samples.items()
    }
