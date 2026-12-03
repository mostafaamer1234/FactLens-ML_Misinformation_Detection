"""Shared fixtures. Everything here is synthetic, so the suite runs in CI without the
116 MB ISOT CSVs (stored in Git LFS) or any network access."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

FAKE_WORDS = ["shocking", "outrage", "destroy", "liberal", "exposed", "insane", "disgusting", "caught", "lies", "slams"]
REAL_WORDS = ["officials", "ministry", "statement", "parliament", "negotiations", "quarterly", "agency", "spokesman",
              "legislation", "tariffs"]
COMMON = ["the", "president", "government", "people", "week", "plan", "city", "country", "report", "vote", "budget",
          "court", "election", "policy", "state", "public", "senator", "campaign", "economy", "health"]


def synthetic_isot(n: int = 400, seed: int = 0, signal: float = 0.5, cues: bool = True) -> pd.DataFrame:
    """Articles whose content words carry label signal, plus ISOT-like publisher cues.

    ``signal`` is the share of class-specific words in each article (0 = content carries
    no label information, so only the cues do).
    """
    rng = np.random.default_rng(seed)
    rows = []
    months = pd.date_range("2016-01-01", periods=12, freq="MS")
    for i in range(n):
        label = i % 2
        words = FAKE_WORDS if label == 1 else REAL_WORDS
        k = 60
        n_sig = int(k * signal)
        body = list(rng.choice(words, n_sig)) + list(rng.choice(COMMON, k - n_sig))
        rng.shuffle(body)
        text = f"story{i} " + " ".join(body)
        title = " ".join(rng.choice(COMMON, 6))
        if cues and label == 0:
            text = "WASHINGTON (Reuters) - " + text.replace(" week ", " ’week’ ")
        if cues and label == 1:
            text = text + ".Featured image via Getty Images"
        rows.append({
            "title": title,
            "text": text,
            "subject": "politicsNews" if label == 0 else "News",
            "date": months[i % 12] + pd.Timedelta(days=int(rng.integers(0, 27))),
            "label": label,
        })
    df = pd.DataFrame(rows)
    df["month"] = df["date"].dt.strftime("%Y-%m")
    return df


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return synthetic_isot()


@pytest.fixture(scope="session")
def trained_model(synthetic_df):
    from factlens.cleaning import build_documents
    from factlens.pipeline import fit_calibrated
    from factlens.splits import cv_folds
    from factlens.topics import fit_topics

    df = synthetic_df.assign(doc=build_documents(synthetic_df["title"], synthetic_df["text"]))
    folds = cv_folds(df, "stratified", n_splits=3)
    model = fit_calibrated("logreg", {"tfidf__ngram_range": (1, 1), "clf__C": 1.0, "tfidf__min_df": 1},
                           df["doc"].tolist(), df["label"].to_numpy(), folds)
    tfidf = model.pipeline[0]
    model.topics = fit_topics(tfidf.transform(df["doc"]), tfidf.get_feature_names_out(), df["label"].to_numpy(),
                              k_range=range(2, 5), n_components=10, sample=200)
    return model, df


@pytest.fixture(scope="session")
def artifact_dir(trained_model, tmp_path_factory):
    from factlens.monitoring import reference_stats, text_stats
    from factlens.registry import save_artifact

    model, df = trained_model
    probs = model.proba_docs(df["doc"].tolist())
    ref = reference_stats(probs, [text_stats(model.pipeline[0], d) for d in df["doc"]])
    metrics = {"test": {"f1": 1.0}, "cross_dataset_liar": None}
    root = tmp_path_factory.mktemp("artifacts")
    return save_artifact(model, metrics, ref, "# card\n", {"synthetic": True}, root=root, version="test-v1")
