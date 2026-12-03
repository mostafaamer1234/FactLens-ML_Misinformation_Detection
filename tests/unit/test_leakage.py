"""Leakage regression tests: a cue that identifies the publisher must not survive cleaning."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from factlens.cleaning import build_documents
from factlens.leakage import audit, cue_features, cue_prevalence, label_pure_tokens
from factlens.modeling import make_pipeline
from factlens.splits import holdout
from tests.conftest import synthetic_isot


def test_cue_features_detect_publisher_markup():
    texts = pd.Series(["WASHINGTON (Reuters) - Officials said on Tuesday.", "Shocking!Featured image via Getty"])
    f = cue_features(texts)
    assert f.loc[0, "reuters_paren"] == 1 and f.loc[0, "caps_dateline"] == 0  # agency dateline, not bare caps
    assert f.loc[0, "said_on_weekday"] == 1
    assert f.loc[1, "featured_image"] == 1 and f.loc[1, "via"] == 1 and f.loc[1, "glued_sentence"] == 1


def test_cleaning_zeroes_markup_cue_prevalence(synthetic_df):
    raw = synthetic_df["title"] + " " + synthetic_df["text"]
    clean = pd.Series(build_documents(synthetic_df["title"], synthetic_df["text"]))
    before = cue_prevalence(raw, synthetic_df["label"])
    after = cue_prevalence(clean, synthetic_df["label"])
    for cue in ("reuters_paren", "agency_dateline", "featured_image", "via", "glued_sentence"):
        assert before.loc[cue].max() > 0.9, cue
    assert before.loc["curly_quotes", "REAL"] > 0.3
    for cue in ("reuters_paren", "agency_dateline", "featured_image", "via", "curly_quotes", "glued_sentence"):
        assert after.loc[cue].max() == 0, cue


def test_label_pure_tokens_flags_planted_shortcut():
    texts = pd.Series([f"common words here {'reuters' if i % 2 == 0 else ''} filler" for i in range(200)])
    labels = pd.Series([0 if i % 2 == 0 else 1 for i in range(200)])
    tokens = {r["token"]: r["share_fake"] for r in label_pure_tokens(texts, labels)}
    assert tokens.get("reuters") == 0.0 and "common" not in tokens


def test_model_cannot_learn_label_when_only_publisher_cues_carry_it():
    """Content carries no signal (signal=0); only datelines/credit lines/typography do.
    On raw text the model is near-perfect; after cleaning it must be near chance."""
    df = synthetic_isot(n=600, seed=3, signal=0.0)
    df["raw"] = df["title"] + " " + df["text"]
    df["doc"] = build_documents(df["title"], df["text"])
    tr, te = holdout(df, "stratified", test_size=0.3)
    scores = {}
    for col in ("raw", "doc"):
        pipe = make_pipeline(LogisticRegression(max_iter=2000), min_df=1, ngram_range=(1, 1), stop_words=None)
        pipe.fit(df[col].iloc[tr], df["label"].iloc[tr])
        scores[col] = (pipe.predict(df[col].iloc[te]) == df["label"].iloc[te]).mean()
    assert scores["raw"] > 0.95
    assert scores["doc"] < 0.62, scores


def test_prediction_invariant_to_publisher_cues(trained_model):
    model, _ = trained_model
    body = "officials said the ministry statement on tariffs was part of quarterly negotiations"
    variants = [
        body,
        "NEW YORK (Reuters) - " + body,
        "LONDON - " + body,
        body + ".Featured image via Getty Images",
        body + " (VIDEO) https://t.co/x @someone pic.twitter.com/abc",
        body.replace("said", "’said’"),
    ]
    probs = model.predict_proba(variants)
    assert np.allclose(probs, probs[0]), probs


def test_audit_reports_cue_baselines_on_raw_and_clean(synthetic_df):
    df = synthetic_df.assign(raw=synthetic_df["title"] + " " + synthetic_df["text"],
                             doc=build_documents(synthetic_df["title"], synthetic_df["text"]))
    tr, te = holdout(df, "stratified")
    raw = audit(df.iloc[tr], df.iloc[te], "raw")["baselines"]
    clean = audit(df.iloc[tr], df.iloc[te], "doc")["baselines"]
    rule = 'rule: no "(Reuters)" -> FAKE'
    assert raw[rule]["macro_f1"] > 0.99
    assert clean[rule]["macro_f1"] < 0.5  # rule now says FAKE for everything
    # metadata stays label-pure in the synthetic data, which is why it is never a feature
    assert clean["metadata: subject column only"]["macro_f1"] > 0.99
