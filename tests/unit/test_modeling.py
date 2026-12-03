import numpy as np

from factlens.cleaning import build_document, build_documents
from factlens.modeling import fit_platt, select_model
from factlens.splits import cv_folds


def test_model_selection_ranks_all_candidates(synthetic_df):
    df = synthetic_df.assign(doc=build_documents(synthetic_df["title"], synthetic_df["text"]))
    folds = cv_folds(df, "grouped", n_splits=3)
    sel = select_model(df["doc"].tolist(), df["label"].to_numpy(), folds, n_jobs=1)
    assert set(sel.leaderboard["model"]) == {"logreg", "linear_svm", "complement_nb"}
    assert len(sel.leaderboard) == 30
    best = sel.leaderboard["cv_f1_mean"].max()
    assert sel.best_name in sel.leaderboard.loc[sel.leaderboard["cv_f1_mean"] >= best - 1e-3, "model"].tolist()
    assert {"cv_roc_auc_mean", "cv_pr_auc_mean", "cv_accuracy_mean"} <= set(sel.leaderboard.columns)


def test_platt_is_monotonic_and_learns_direction():
    rng = np.random.default_rng(0)
    s = rng.normal(size=2000)
    y = (rng.uniform(size=2000) < 1 / (1 + np.exp(-2 * s))).astype(int)
    a, b = fit_platt(s, y)
    assert 1.5 < a < 2.5 and abs(b) < 0.3


def test_model_applies_cleaning_itself(trained_model):
    model, _ = trained_model
    text, title = "WASHINGTON (Reuters) - officials said the ministry statement", "Budget talks"
    direct = model.proba_docs([build_document(title, text)])
    assert np.allclose(model.predict_proba([text], [title]), direct)
    assert set(model.predict([text, "shocking outrage exposed lies"])) <= {0, 1}


def test_trained_model_separates_synthetic_classes(trained_model):
    model, df = trained_model
    p = model.proba_docs(df["doc"].tolist())
    assert ((p >= 0.5) == df["label"].to_numpy()).mean() > 0.95
    assert ((p > 0) & (p < 1)).all()
