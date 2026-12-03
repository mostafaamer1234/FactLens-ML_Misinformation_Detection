"""Train/test splits and cross-validation folds.

Two strategies, both stratified by label:

* ``stratified``: random documents. The standard setup, and the optimistic one: stories
  about the same event in the same week sit on both sides of the split.
* ``grouped`` (headline): whole publication *months* are held out together
  (``StratifiedGroupKFold`` with groups = ``YYYY-MM``). A month is a news cycle, so the
  test set contains events the model never saw. ISOT has no outlet/author column for
  REAL articles (all Reuters), and ``subject`` is label-pure, so month is the only usable
  grouping key; near-duplicates are already removed before this step.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from .config import SEED

SplitKind = Literal["stratified", "grouped"]


def holdout(df: pd.DataFrame, kind: SplitKind, test_size: float = 0.2, group_col: str = "month",
            seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Return positional train and test indices."""
    idx = np.arange(len(df))
    y = df["label"].to_numpy()
    if kind == "stratified":
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
        return np.sort(tr), np.sort(te)
    if kind == "grouped":
        n_splits = max(2, round(1 / test_size))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, te = next(sgkf.split(idx, y, groups=df[group_col].to_numpy()))
        return np.sort(tr), np.sort(te)
    raise ValueError(f"unknown split kind {kind!r}")


def cv_folds(df: pd.DataFrame, kind: SplitKind, n_splits: int = 5, group_col: str = "month",
             seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialised CV folds (a list, so every candidate model sees identical folds)."""
    y = df["label"].to_numpy()
    idx = np.arange(len(df))
    if kind == "stratified":
        return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx, y))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(idx, y, groups=df[group_col].to_numpy()))


def assert_disjoint_groups(train: pd.DataFrame, test: pd.DataFrame, group_col: str = "month") -> None:
    overlap = set(train[group_col]) & set(test[group_col])
    if overlap:
        raise AssertionError(f"groups appear in both train and test: {sorted(overlap)[:5]}")
