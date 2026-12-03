"""Leakage audit: how far can you get *without reading the story*?

If a model that only sees publisher fingerprints scores near the full model, the full
model's score is mostly measuring the fingerprint. The audit reports, on the same
held-out split as the real model:

* single-rule baselines: "contains (Reuters)", and "starts with a bare ALL-CAPS dateline
  without an agency" (a negative control: REAL datelines always name Reuters, so this
  rule carries no signal and should sit near the always-FAKE score);
* a cue-only logistic regression on ~15 non-content features (markup, typography);
* metadata-only baselines (the ``subject`` column, the publication date);
* label-pure frequent tokens: words that appear in >=1% of documents and almost only
  in one class, which is what a shortcut looks like to a bag-of-words model.

Run it on raw and on cleaned text; the cleaned numbers should fall towards chance for
everything the TF-IDF model can see.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .metrics import classification_metrics

# Each cue: name -> (regex, flags). Computed as a 0/1 or rate feature per document.
CUE_PATTERNS: dict[str, str] = {
    "reuters_paren": r"\(reuters\)",
    "agency_dateline": r"^[^\n]{0,120}?\((?:reuters|ap|afp)\)\s*[-–—]",
    "caps_dateline": r"(?-i:^\s*[A-Z][A-Z.'&/]+(?:[ ,]+[A-Z][A-Z.'&/]*){0,4}\s+[-–—]\s+)",
    "curly_quotes": "[‘’“”]",
    "nbsp": " ",
    "glued_sentence": r"(?-i:[a-z][.!?][A-Z][a-z])",
    "glued_year": r"(?-i:\b(?:19|20)\d{2}[A-Z][a-z])",
    "source_link": r"\bsource link",
    "broken_contraction": r"\b(?:don|doesn|isn|wasn|didn|can|won|it|he|she|that)\s(?:t|s)\b",
    "featured_image": r"featured image",
    "credit_line": r"(?:photo|image)s?\s+(?:by|via|credit)",
    "url": r"https?://|www\.",
    "handle": r"@\w+",
    "pic_twitter": r"pic\.twitter\.com",
    "via": r"\bvia\b",
    "media_tag": r"[\(\[]\s*(?:video|images?|graphic|tweets?|watch)",
    "said_on_weekday": r"said on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
}
_COMPILED = {k: re.compile(p, re.IGNORECASE | re.MULTILINE) for k, p in CUE_PATTERNS.items()}
_WORD = re.compile(r"[A-Za-z]{2,}")


def cue_features(texts: pd.Series) -> pd.DataFrame:
    """Non-content features: regex cues plus case and punctuation style."""
    feats = {name: texts.map(lambda t, rx=rx: float(bool(rx.search(t)))) for name, rx in _COMPILED.items()}

    def caps_ratio(t: str) -> float:
        words = _WORD.findall(t)
        return sum(w.isupper() for w in words) / len(words) if words else 0.0

    feats["all_caps_word_ratio"] = texts.map(caps_ratio)
    feats["exclamations_per_1k"] = texts.map(lambda t: 1000 * t.count("!") / max(len(t), 1))
    feats["log_length"] = texts.map(lambda t: np.log1p(len(t)))
    return pd.DataFrame(feats, index=texts.index)


def cue_prevalence(texts: pd.Series, labels: pd.Series) -> pd.DataFrame:
    """Share of FAKE and REAL documents that contain each binary cue."""
    feats = cue_features(texts)[list(CUE_PATTERNS)]
    table = feats.groupby(labels.values).mean().T
    table.columns = ["REAL" if c == 0 else "FAKE" for c in table.columns]
    return table[["FAKE", "REAL"]].round(4)


def label_pure_tokens(texts: pd.Series, labels: pd.Series, min_doc_frac: float = 0.01,
                      purity: float = 0.98, top: int = 25) -> list[dict]:
    """Frequent tokens that almost only occur in one class: shortcut candidates."""
    vec = CountVectorizer(binary=True, min_df=min_doc_frac, lowercase=True)
    x = vec.fit_transform(texts)
    y = np.asarray(labels)
    fake_counts = np.asarray(x[y == 1].sum(axis=0)).ravel()
    real_counts = np.asarray(x[y == 0].sum(axis=0)).ravel()
    total = fake_counts + real_counts
    share_fake = fake_counts / np.maximum(total, 1)
    vocab = vec.get_feature_names_out()
    rows = []
    for i in np.argsort(-total):
        if share_fake[i] >= purity or share_fake[i] <= 1 - purity:
            rows.append({"token": vocab[i], "docs": int(total[i]), "share_fake": round(float(share_fake[i]), 4)})
        if len(rows) >= top:
            break
    return rows


def _rule_metrics(y_true: pd.Series, pred_fake: pd.Series) -> dict:
    p = pred_fake.astype(float).to_numpy()
    return classification_metrics(y_true.to_numpy(), p)


def audit(train: pd.DataFrame, test: pd.DataFrame, text_col: str) -> dict:
    """Score cue-only baselines on ``test`` after fitting any learned ones on ``train``.

    ``train``/``test`` need columns: ``text_col``, ``label``, ``subject``, ``date``.
    """
    results: dict[str, dict] = {}
    t_text = test[text_col]
    y_test = test["label"]

    results['rule: no "(Reuters)" -> FAKE'] = _rule_metrics(
        y_test, ~t_text.str.contains(r"\(reuters\)", case=False, regex=True)
    )
    results["rule: no bare ALL-CAPS dateline (no agency) -> FAKE"] = _rule_metrics(
        y_test, ~t_text.str.contains(CUE_PATTERNS["caps_dateline"], regex=True)
    )

    cue_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cue_model.fit(cue_features(train[text_col]), train["label"])
    p = cue_model.predict_proba(cue_features(t_text))[:, 1]
    results["cue-only logistic regression (20 style features)"] = classification_metrics(y_test.to_numpy(), p)

    subj = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=1000))
    subj.fit(train[["subject"]], train["label"])
    results["metadata: subject column only"] = classification_metrics(
        y_test.to_numpy(), subj.predict_proba(test[["subject"]])[:, 1]
    )

    def ordinal(d: pd.Series) -> np.ndarray:
        return (pd.to_datetime(d) - pd.Timestamp("1970-01-01")).dt.days.to_numpy().reshape(-1, 1)

    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(ordinal(train["date"]), train["label"])
    results["metadata: publication date only (depth-4 tree)"] = classification_metrics(
        y_test.to_numpy(), tree.predict_proba(ordinal(test["date"]))[:, 1]
    )

    return {
        "baselines": results,
        "cue_prevalence": cue_prevalence(pd.concat([train[text_col], t_text]),
                                         pd.concat([train["label"], y_test])).to_dict(orient="index"),
        "label_pure_tokens": label_pure_tokens(train[text_col], train["label"]),
    }
