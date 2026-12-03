"""Prediction logging and a simple drift check.

Each prediction is appended to a JSON-lines log. The raw text is *not* stored, only a
SHA-256 of it plus summary numbers (length, share of out-of-vocabulary tokens, score).

The drift check compares recent predictions against reference statistics saved with the
model (computed on the held-out test set at training time):

* score drift: Population Stability Index (PSI) of P(FAKE) over 10 fixed bins.
  Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift;
* vocabulary drift: mean share of tokens the TF-IDF vocabulary has never seen;
* length drift: median token count vs. the training reference.

None of these needs labels, so they can run continuously; they tell you *when* to go
and label a sample, not whether the model is right.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np

SCORE_BINS = np.linspace(0.0, 1.0, 11)
PSI_WARN, PSI_ALERT = 0.1, 0.25


def text_stats(tfidf, doc: str) -> dict:
    """Token count and out-of-vocabulary share of one cleaned document (unigrams only)."""
    analyzer = tfidf.build_analyzer()
    tokens = [t for t in analyzer(doc) if " " not in t]
    if not tokens:
        return {"n_tokens": 0, "oov_rate": 1.0}
    vocab = tfidf.vocabulary_
    oov = sum(t not in vocab for t in tokens) / len(tokens)
    return {"n_tokens": len(tokens), "oov_rate": round(float(oov), 4)}


def histogram(values: np.ndarray, bins: np.ndarray = SCORE_BINS) -> list[float]:
    counts, _ = np.histogram(np.clip(values, 0, 1), bins=bins)
    return (counts / max(counts.sum(), 1)).round(6).tolist()


def psi(expected: list[float], actual: list[float], eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def reference_stats(probs: np.ndarray, stats: list[dict]) -> dict:
    n_tokens = np.array([s["n_tokens"] for s in stats])
    oov = np.array([s["oov_rate"] for s in stats])
    return {
        "n": int(len(probs)),
        "score_hist": histogram(np.asarray(probs)),
        "score_bins": SCORE_BINS.tolist(),
        "n_tokens_p05": float(np.quantile(n_tokens, 0.05)),
        "n_tokens_median": float(np.median(n_tokens)),
        "n_tokens_p95": float(np.quantile(n_tokens, 0.95)),
        "oov_rate_mean": float(oov.mean()),
        "oov_rate_p95": float(np.quantile(oov, 0.95)),
    }


class PredictionLogger:
    """Thread-safe JSON-lines logger. Pass ``path=None`` to disable."""

    def __init__(self, path: Path | str | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, *, model_version: str, text: str, prob_fake: float, label: str, n_tokens: int,
            oov_rate: float, latency_ms: float) -> None:
        if not self.path:
            return
        record = {
            "ts": round(time.time(), 3),
            "model_version": model_version,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "n_chars": len(text),
            "n_tokens": n_tokens,
            "oov_rate": oov_rate,
            "prob_fake": round(float(prob_fake), 6),
            "label": label,
            "latency_ms": round(float(latency_ms), 2),
        }
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


def read_log(path: Path | str, last: int | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if last:
        lines = lines[-last:]
    return [json.loads(line) for line in lines if line.strip()]


def drift_report(records: list[dict], reference: dict, min_n: int = 50) -> dict:
    """Compare logged predictions with the training-time reference."""
    if not records:
        return {"n": 0, "status": "no_data", "alerts": []}
    probs = np.array([r["prob_fake"] for r in records])
    oov = np.array([r["oov_rate"] for r in records])
    n_tokens = np.array([r["n_tokens"] for r in records])
    score_psi = psi(reference["score_hist"], histogram(probs))
    alerts = []
    if score_psi > PSI_ALERT:
        alerts.append(f"score PSI {score_psi:.3f} > {PSI_ALERT}: major shift in P(FAKE) distribution")
    elif score_psi > PSI_WARN:
        alerts.append(f"score PSI {score_psi:.3f} > {PSI_WARN}: moderate shift in P(FAKE) distribution")
    if oov.mean() > reference["oov_rate_p95"]:
        alerts.append(
            f"mean OOV rate {oov.mean():.3f} above the training 95th percentile "
            f"{reference['oov_rate_p95']:.3f}: inputs use vocabulary the model never saw"
        )
    med = float(np.median(n_tokens))
    if med < reference["n_tokens_p05"] or med > reference["n_tokens_p95"]:
        alerts.append(
            f"median length {med:.0f} tokens is outside the training 5-95% range "
            f"[{reference['n_tokens_p05']:.0f}, {reference['n_tokens_p95']:.0f}]"
        )
    status = "insufficient_data" if len(records) < min_n else ("drift" if alerts else "ok")
    return {
        "n": int(len(records)),
        "status": status,
        "score_psi": round(score_psi, 4),
        "fake_rate_predicted": round(float((probs >= 0.5).mean()), 4),
        "oov_rate_mean": round(float(oov.mean()), 4),
        "reference_oov_rate_mean": round(float(reference["oov_rate_mean"]), 4),
        "n_tokens_median": med,
        "reference_n_tokens_median": reference["n_tokens_median"],
        "alerts": alerts,
    }
