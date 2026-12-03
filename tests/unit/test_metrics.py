import numpy as np
import pytest

from factlens.metrics import bootstrap_ci, classification_metrics, expected_calibration_error, reliability_table


def test_known_confusion_matrix():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.3, 0.1, 0.6, 0.2, 0.4, 0.7])
    m = classification_metrics(y, p)
    assert m["confusion"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 3}
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(0.75) and m["f1"] == pytest.approx(0.75)
    assert m["roc_auc"] == pytest.approx(0.875)
    assert 0 < m["brier"] < 0.25


def test_hard_rule_inputs_and_single_class_are_handled():
    m = classification_metrics(np.array([1, 0, 1]), np.array([1, 0, 0]))
    assert m["roc_auc"] == pytest.approx(0.75)
    single = classification_metrics(np.array([1, 1]), np.array([0.9, 0.8]))
    assert np.isnan(single["roc_auc"])


def test_calibration_tools():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20_000)
    y = (rng.uniform(size=p.size) < p).astype(int)  # perfectly calibrated by construction
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 0.3 + 0.7, 0, 1)) > 0.2
    table = reliability_table(y, p)
    assert len(table) == 10 and sum(r["count"] for r in table) == p.size


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 500), 0, 1)
    ci = bootstrap_ci(y, p, n_boot=200)
    point = classification_metrics(y, p)
    for k, (lo, hi) in ci.items():
        assert lo <= point[k] <= hi
