import numpy as np
import pytest

from factlens.explain import explain_document, linear_weights, top_features
from factlens.modeling import FactLensModel, build_selected, fit_platt, raw_score


@pytest.mark.parametrize("name,params", [
    ("logreg", {"clf__C": 1.0}),
    ("linear_svm", {"clf__C": 0.4}),
    ("complement_nb", {"clf__alpha": 0.1}),
])
def test_contributions_exactly_decompose_calibrated_logit(trained_model, name, params):
    _, df = trained_model
    docs, y = np.asarray(df["doc"].tolist(), dtype=object), df["label"].to_numpy()
    pipe = build_selected(name, {**params, "tfidf__min_df": 1, "tfidf__ngram_range": (1, 1)}).fit(docs, y)
    a, b = fit_platt(raw_score(pipe, docs), y)
    model = FactLensModel(pipeline=pipe, platt_a=a, platt_b=b)
    doc = docs[0]
    exp = explain_document(model, doc, top_k=500)
    prob = model.proba_docs([doc])[0]
    total = exp["intercept"] + sum(t["contribution"] for t in exp["toward_fake"] + exp["toward_real"])
    assert total == pytest.approx(np.log(prob / (1 - prob)), abs=1e-2)
    assert exp["logit"] == pytest.approx(np.log(prob / (1 - prob)), abs=1e-3)
    vocab, w, _ = linear_weights(pipe)
    assert len(vocab) == len(w)


def test_top_features_point_the_right_way(trained_model):
    model, _ = trained_model
    top = top_features(model, k=5)
    fake_terms = {t["term"] for t in top["fake"]}
    real_terms = {t["term"] for t in top["real"]}
    assert fake_terms & {"shocking", "outrage", "destroy", "liberal", "exposed", "insane", "disgusting", "caught", "lies", "slams"}
    assert real_terms & {"officials", "ministry", "statement", "parliament", "negotiations", "quarterly", "agency"}
    assert all(t["weight"] > 0 for t in top["fake"]) and all(t["weight"] < 0 for t in top["real"])


def test_listed_contributions_are_never_zero(trained_model):
    model, df = trained_model
    exp = explain_document(model, df["doc"].iloc[1], top_k=500)
    assert all(t["contribution"] > 0 for t in exp["toward_fake"])
    assert all(t["contribution"] < 0 for t in exp["toward_real"])
