"""Explanations for a linear text model.

For every candidate the raw score is linear in the TF-IDF vector x:

    s(x) = sum_i w_i * x_i + b

(logistic regression and linear SVM: ``coef_`` / ``intercept_``; Complement NB:
the difference of the two classes' ``feature_log_prob_`` rows, intercept 0). The
calibrated log-odds is a * s(x) + c, so

    contribution_i = a * w_i * x_i

is an *exact* additive decomposition of the calibrated log-odds (not an approximation
such as LIME or SHAP sampling). Caveat: TF-IDF rows are L2-normalised, so adding words
to a document slightly changes every other word's x_i.
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline

from .modeling import FactLensModel


def linear_weights(pipeline: Pipeline) -> tuple[np.ndarray, np.ndarray, float]:
    """(vocabulary, weights oriented towards FAKE, intercept) of a fitted pipeline."""
    tfidf, clf = pipeline[0], pipeline[-1]
    vocab = tfidf.get_feature_names_out()
    if hasattr(clf, "coef_") and not hasattr(clf, "feature_log_prob_"):
        w = np.asarray(clf.coef_).ravel()
        b = float(np.asarray(clf.intercept_).ravel()[0])
    elif hasattr(clf, "feature_log_prob_"):
        flp = clf.feature_log_prob_
        w = flp[1] - flp[0]
        b = 0.0
    else:
        raise TypeError(f"{type(clf).__name__} is not a supported linear model")
    if list(clf.classes_) != [0, 1]:
        raise ValueError("expected classes [0, 1]")
    return vocab, w, b


def top_features(model: FactLensModel, k: int = 20) -> dict[str, list[dict]]:
    vocab, w, _ = linear_weights(model.pipeline)
    order = np.argsort(w)
    return {
        "fake": [{"term": vocab[i], "weight": round(float(model.platt_a * w[i]), 4)} for i in order[::-1][:k]],
        "real": [{"term": vocab[i], "weight": round(float(model.platt_a * w[i]), 4)} for i in order[:k]],
    }


def explain_document(model: FactLensModel, doc: str, top_k: int = 8) -> dict:
    """Per-term contributions to the calibrated log-odds of FAKE for one cleaned document."""
    vocab, w, b = linear_weights(model.pipeline)
    x = model.pipeline[0].transform([doc])
    contrib = model.platt_a * w[x.indices] * x.data
    intercept = model.platt_a * b + model.platt_b
    order = np.argsort(contrib)
    toward_fake = [
        {"term": vocab[x.indices[i]], "contribution": round(float(contrib[i]), 4)}
        for i in order[::-1][:top_k] if round(float(contrib[i]), 4) > 0
    ]
    toward_real = [
        {"term": vocab[x.indices[i]], "contribution": round(float(contrib[i]), 4)}
        for i in order[:top_k] if round(float(contrib[i]), 4) < 0
    ]
    return {
        "intercept": round(float(intercept), 4),
        "logit": round(float(contrib.sum() + intercept), 4),
        "toward_fake": toward_fake,
        "toward_real": toward_real,
        "n_terms_scored": int(len(x.indices)),
    }
