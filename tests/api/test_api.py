import pytest
from fastapi.testclient import TestClient

from factlens.api import create_app
from factlens.config import MAX_BATCH_ITEMS, MAX_INPUT_CHARS, MAX_REQUEST_BYTES

ARTICLE = ("Officials said the ministry statement on tariffs followed quarterly negotiations with parliament, "
           "and a spokesman for the agency said the legislation would be voted on next week.")


@pytest.fixture()
def client(artifact_dir, tmp_path):
    app = create_app(model_path=artifact_dir, log_path=tmp_path / "predictions.jsonl")
    with TestClient(app) as c:
        c.log_path = tmp_path / "predictions.jsonl"
        yield c


def test_health_reports_model_version(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_version": "test-v1", "service_version": "2.0.0"}


def test_model_endpoint_exposes_card_and_metrics(client):
    body = client.get("/model").json()
    assert body["version"] == "test-v1" and body["model_card_md"].startswith("# card")
    assert body["test_metrics"] == {"f1": 1.0}


def test_predict_contract(client):
    r = client.post("/predict", json={"text": ARTICLE, "title": "Tariff talks", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"FAKE", "REAL"} and 0 <= body["prob_fake"] <= 1
    assert body["model_version"] == "test-v1" and body["threshold"] == 0.5
    assert len(body["explanation"]["toward_real"]) <= 3
    assert body["topic"]["id"] >= 0 and body["disclaimer"]
    assert body["label"] == "REAL"  # synthetic REAL vocabulary


def test_prediction_ignores_dateline_at_the_api_level(client):
    a = client.post("/predict", json={"text": ARTICLE}).json()["prob_fake"]
    b = client.post("/predict", json={"text": "WASHINGTON (Reuters) - " + ARTICLE}).json()["prob_fake"]
    assert a == b


def test_explain_false_omits_explanation(client):
    assert client.post("/predict", json={"text": ARTICLE, "explain": False}).json()["explanation"] is None


def test_batch(client):
    r = client.post("/predict/batch", json={"items": [{"text": ARTICLE}, {"text": "shocking outrage lies exposed"}]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


@pytest.mark.parametrize("payload", [
    {"text": ""},
    {"text": "x" * (MAX_INPUT_CHARS + 1)},
    {"text": "ok", "title": "t" * 1001},
    {"text": "ok", "top_k": 0},
    {"no_text": "x"},
])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_markup_only_input_is_rejected(client):
    r = client.post("/predict", json={"text": "https://example.com @handle pic.twitter.com/x"})
    assert r.status_code == 422 and "no scorable words" in r.json()["detail"]


def test_oversized_body_and_batch_rejected(client):
    big = "a" * (MAX_REQUEST_BYTES + 10)
    assert client.post("/predict", content=big, headers={"content-type": "application/json"}).status_code == 413
    items = [{"text": ARTICLE}] * (MAX_BATCH_ITEMS + 1)
    assert client.post("/predict/batch", json={"items": items}).status_code == 422


def test_short_input_gets_a_warning(client):
    body = client.post("/predict", json={"text": "officials said"}).json()
    assert any("short input" in w for w in body["warnings"])


def test_predictions_are_logged_without_raw_text_and_drift_endpoint_works(client):
    for _ in range(3):
        client.post("/predict", json={"text": ARTICLE})
    lines = client.log_path.read_text().splitlines()
    assert len(lines) == 3 and "ministry" not in lines[0]
    drift = client.get("/monitoring/drift").json()
    assert drift["n"] == 3 and drift["status"] == "insufficient_data"


def test_missing_model_gives_503(tmp_path):
    app = create_app(model_path=tmp_path / "nope", log_path="")
    with TestClient(app) as c:
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False
        assert c.post("/predict", json={"text": ARTICLE}).status_code == 503
