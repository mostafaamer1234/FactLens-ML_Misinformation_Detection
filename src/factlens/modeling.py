"""Candidate models, cross-validated selection, and Platt calibration.

Every candidate is ``TF-IDF -> linear classifier`` inside one scikit-learn ``Pipeline``,
so the vectoriser is re-fitted on each training fold and never sees the held-out fold.

Candidates (all linear, so explanations stay exact):
  * logistic regression (L2), C searched;
  * linear SVM (hinge loss), C searched; no native probabilities;
  * Complement Naive Bayes, alpha searched; strong, fast baseline for text.
The TF-IDF n-gram range is searched for each. Grids span two orders of magnitude so the
selected value is not on the edge (a first run with narrower grids picked the edge). Selection metric: mean CV F1 for FAKE;
among configurations within 0.001 of the
best, the first in a fixed order wins (candidate list order, then ascending C), which
prefers stronger regularisation when the difference is noise (CV std is ~0.002).

Calibration: the selected pipeline's raw score s(x) (a log-odds-like margin) is mapped
to a probability with Platt scaling, p = sigmoid(a * s + b), where a and b are fitted on
*out-of-fold* scores from the training set only. Platt is monotonic, so ranking metrics
(ROC-AUC) are unchanged, and because it is affine in s the per-word explanation stays an
exact decomposition of the calibrated log-odds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .cleaning import CLEANING_VERSION, build_document
from .config import SEED

TFIDF_PARAMS = dict(
    lowercase=True,
    strip_accents="unicode",
    stop_words="english",
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.9,
    max_features=200_000,
    sublinear_tf=True,
    dtype=np.float32,
)

CV_SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision", "accuracy": "accuracy"}


def make_pipeline(clf, memory: Memory | str | None = None, **tfidf_overrides) -> Pipeline:
    return Pipeline(
        [("tfidf", TfidfVectorizer(**{**TFIDF_PARAMS, **tfidf_overrides})), ("clf", clf)],
        memory=memory,
    )


def candidates() -> dict[str, tuple[object, dict]]:
    ngram_grid = {"tfidf__ngram_range": [(1, 1), (1, 2)]}
    return {
        "logreg": (
            LogisticRegression(max_iter=5000, random_state=SEED),
            {**ngram_grid, "clf__C": [1.0, 4.0, 16.0, 64.0, 256.0]},
        ),
        "linear_svm": (
            LinearSVC(random_state=SEED),
            {**ngram_grid, "clf__C": [0.1, 0.4, 1.6, 6.4, 25.6]},
        ),
        "complement_nb": (
            ComplementNB(),
            {**ngram_grid, "clf__alpha": [0.003, 0.01, 0.03, 0.1, 0.3]},
        ),
    }


def raw_score(pipeline: Pipeline, docs) -> np.ndarray:
    """Real-valued score, higher = more FAKE-like (decision function or log-odds)."""
    clf = pipeline[-1]
    if hasattr(clf, "decision_function"):
        s = pipeline.decision_function(docs)
    else:
        logp = pipeline.predict_log_proba(docs)
        s = logp[:, 1] - logp[:, 0]
    if list(clf.classes_) != [0, 1]:
        raise ValueError(f"expected classes [0, 1], got {clf.classes_}")
    return np.asarray(s, dtype=float)


@dataclass
class SelectionResult:
    leaderboard: pd.DataFrame
    best_name: str
    best_params: dict
    seconds: float

    def to_dict(self) -> dict:
        return {
            "best_name": self.best_name,
            "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.best_params.items()},
            "seconds": round(self.seconds, 1),
            "leaderboard": self.leaderboard.to_dict(orient="records"),
        }


def select_model(docs: list[str], y: np.ndarray, folds, cache_dir: Path | None = None,
                 n_jobs: int = 4, primary: str = "f1") -> SelectionResult:
    """Grid-search every candidate on the same CV folds and rank by mean ``primary``."""
    memory = Memory(str(cache_dir), verbose=0) if cache_dir else None
    rows = []
    t0 = time.time()
    for name, (clf, grid) in candidates().items():
        search = GridSearchCV(make_pipeline(clf, memory=memory), grid, scoring=CV_SCORING, refit=False,
                              cv=folds, n_jobs=n_jobs, error_score="raise")
        search.fit(docs, y)
        res = search.cv_results_
        for i, params in enumerate(res["params"]):
            row = {"model": name, "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}}
            for m in CV_SCORING:
                row[f"cv_{m}_mean"] = float(res[f"mean_test_{m}"][i])
                row[f"cv_{m}_std"] = float(res[f"std_test_{m}"][i])
            row["fit_seconds_mean"] = float(res["mean_fit_time"][i])
            rows.append(row)
    board = pd.DataFrame(rows)
    board["order"] = range(len(board))
    best_score = board[f"cv_{primary}_mean"].max()
    best = board[board[f"cv_{primary}_mean"] >= best_score - 1e-3].sort_values("order").iloc[0]
    board = board.sort_values(f"cv_{primary}_mean", ascending=False).drop(columns="order").reset_index(drop=True)
    params = {k: (tuple(v) if isinstance(v, list) else v) for k, v in best["params"].items()}
    return SelectionResult(board, best["model"], params, time.time() - t0)


def build_selected(name: str, params: dict) -> Pipeline:
    clf, _ = candidates()[name]
    return make_pipeline(clone(clf)).set_params(**params)


def out_of_fold_scores(pipeline: Pipeline, docs: list[str], y: np.ndarray, folds) -> np.ndarray:
    docs_arr = np.asarray(docs, dtype=object)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        fitted = clone(pipeline).fit(docs_arr[tr], y[tr])
        oof[te] = raw_score(fitted, docs_arr[te])
    if np.isnan(oof).any():
        raise ValueError("folds do not cover every training row")
    return oof


def fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(scores.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


@dataclass
class FactLensModel:
    """The served object: cleaning + fitted pipeline + Platt calibration (+ topics)."""

    pipeline: Pipeline
    platt_a: float = 1.0
    platt_b: float = 0.0
    threshold: float = 0.5
    cleaning_version: str = CLEANING_VERSION
    model_name: str = ""
    topics: object | None = None
    meta: dict = field(default_factory=dict)

    @staticmethod
    def prepare(text: str, title: str | None = None) -> str:
        return build_document(title, text)

    def score_docs(self, docs) -> np.ndarray:
        return raw_score(self.pipeline, docs)

    def proba_docs(self, docs) -> np.ndarray:
        """Calibrated P(FAKE) for already-cleaned documents."""
        return _sigmoid(self.platt_a * self.score_docs(docs) + self.platt_b)

    def predict_proba(self, texts: list[str], titles: list[str | None] | None = None) -> np.ndarray:
        """Calibrated P(FAKE) for raw text; cleaning is applied here, as in training."""
        titles = titles or [None] * len(texts)
        return self.proba_docs([self.prepare(t, ti) for t, ti in zip(texts, titles, strict=True)])

    def predict(self, texts: list[str], titles: list[str | None] | None = None) -> np.ndarray:
        return (self.predict_proba(texts, titles) >= self.threshold).astype(int)
