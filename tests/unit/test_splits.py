import numpy as np
import pytest

from factlens.splits import assert_disjoint_groups, cv_folds, holdout


def test_stratified_holdout_keeps_label_balance(synthetic_df):
    tr, te = holdout(synthetic_df, "stratified", test_size=0.25)
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == len(synthetic_df)
    assert abs(synthetic_df["label"].iloc[te].mean() - synthetic_df["label"].mean()) < 0.02


def test_grouped_holdout_never_shares_a_month(synthetic_df):
    tr, te = holdout(synthetic_df, "grouped", test_size=0.25)
    assert_disjoint_groups(synthetic_df.iloc[tr], synthetic_df.iloc[te])


def test_grouped_cv_folds_are_disjoint_and_cover_everything(synthetic_df):
    folds = cv_folds(synthetic_df, "grouped", n_splits=3)
    covered = np.concatenate([te for _, te in folds])
    assert sorted(covered) == list(range(len(synthetic_df)))
    for tr, te in folds:
        assert not set(synthetic_df["month"].iloc[tr]) & set(synthetic_df["month"].iloc[te])


def test_overlap_is_detected(synthetic_df):
    with pytest.raises(AssertionError):
        assert_disjoint_groups(synthetic_df, synthetic_df)


def test_unknown_split_kind(synthetic_df):
    with pytest.raises(ValueError):
        holdout(synthetic_df, "random-ish")
