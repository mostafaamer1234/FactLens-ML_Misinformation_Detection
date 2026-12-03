import json

import numpy as np

from factlens.monitoring import PredictionLogger, drift_report, histogram, psi, read_log, reference_stats


def _ref():
    rng = np.random.default_rng(0)
    probs = rng.beta(0.5, 0.5, 2000)
    stats = [{"n_tokens": int(n), "oov_rate": float(o)} for n, o in zip(rng.integers(100, 600, 2000),
                                                                         rng.uniform(0, 0.1, 2000), strict=True)]
    return reference_stats(probs, stats), probs


def test_psi_is_zero_for_identical_and_large_for_shifted():
    ref, probs = _ref()
    assert psi(ref["score_hist"], histogram(probs)) < 1e-6
    assert psi(ref["score_hist"], histogram(np.full(500, 0.97))) > 0.25


def test_drift_report_flags_score_vocab_and_length_shift():
    ref, _ = _ref()
    ok = [{"prob_fake": float(p), "oov_rate": 0.05, "n_tokens": 300} for p in np.random.default_rng(1).beta(0.5, 0.5, 300)]
    assert drift_report(ok, ref)["status"] == "ok"
    shifted = [{"prob_fake": 0.97, "oov_rate": 0.6, "n_tokens": 12} for _ in range(300)]
    rep = drift_report(shifted, ref)
    assert rep["status"] == "drift" and len(rep["alerts"]) == 3
    assert drift_report([], ref)["status"] == "no_data"
    assert drift_report(ok[:10], ref)["status"] == "insufficient_data"


def test_logger_stores_hash_not_text(tmp_path):
    path = tmp_path / "log" / "p.jsonl"
    logger = PredictionLogger(path)
    logger.log(model_version="v", text="secret article text", prob_fake=0.7, label="FAKE", n_tokens=3,
               oov_rate=0.0, latency_ms=1.0)
    raw = path.read_text()
    assert "secret" not in raw
    rec = read_log(path)[0]
    assert rec["label"] == "FAKE" and len(rec["text_sha256"]) == 64
    assert json.loads(raw.splitlines()[0])["prob_fake"] == 0.7
    PredictionLogger(None).log(model_version="v", text="x", prob_fake=0.1, label="REAL", n_tokens=1,
                               oov_rate=0, latency_ms=0)  # disabled logger is a no-op
