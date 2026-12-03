"""FastAPI service for a trained FactLens artifact.

    uvicorn factlens.api:app --port 8000          # model from artifacts/LATEST
    FACTLENS_MODEL=artifacts/<version> uvicorn factlens.api:app

Endpoints: GET /health, GET /model, POST /predict, POST /predict/batch, GET /monitoring/drift.

Input limits: request body <= MAX_REQUEST_BYTES (413 otherwise), text <= MAX_INPUT_CHARS,
title <= MAX_TITLE_CHARS, batch <= MAX_BATCH_ITEMS (422 otherwise), and at least one
scorable word after cleaning (422). The model is loaded once at startup; if it is
missing, /health reports 503 and prediction endpoints return 503.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import MAX_BATCH_ITEMS, MAX_INPUT_CHARS, MAX_REQUEST_BYTES, MAX_TITLE_CHARS
from .explain import explain_document
from .modeling import FactLensModel
from .monitoring import PredictionLogger, drift_report, read_log, text_stats
from .registry import load_artifact

log = logging.getLogger("factlens.api")

DISCLAIMER = (
    "Scores writing style against a 2015-2018 dataset of Reuters stories (REAL) and partisan "
    "sites (FAKE). It does not check facts; on fact-checked claims from another dataset it is "
    "close to chance."
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS, description="Article body or full article")
    title: str | None = Field(None, max_length=MAX_TITLE_CHARS)
    explain: bool = True
    top_k: int = Field(8, ge=1, le=50)


class BatchRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=MAX_BATCH_ITEMS)


class TermContribution(BaseModel):
    term: str
    contribution: float


class Explanation(BaseModel):
    intercept: float
    logit: float
    toward_fake: list[TermContribution]
    toward_real: list[TermContribution]
    n_terms_scored: int


class Topic(BaseModel):
    id: int
    top_terms: list[str]
    train_size: int
    train_fake_share: float


class PredictResponse(BaseModel):
    label: Literal["FAKE", "REAL"]
    prob_fake: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    model_version: str
    explanation: Explanation | None = None
    topic: Topic | None = None
    warnings: list[str] = []
    disclaimer: str = DISCLAIMER


class BatchResponse(BaseModel):
    results: list[PredictResponse]


class Health(BaseModel):
    status: Literal["ok", "model_not_loaded"]
    model_loaded: bool
    model_version: str | None
    service_version: str = __version__


class _State:
    def __init__(self) -> None:
        self.model: FactLensModel | None = None
        self.metadata: dict = {}
        self.logger = PredictionLogger(None)
        self.load_error: str | None = None


def create_app(model_path: str | Path | None = None, log_path: str | Path | None = None) -> FastAPI:
    state = _State()
    model_path = model_path or os.environ.get("FACTLENS_MODEL", "latest")
    log_path = log_path if log_path is not None else os.environ.get("FACTLENS_PREDICTION_LOG", "logs/predictions.jsonl")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            state.model, state.metadata = load_artifact(model_path)
            log.info("loaded model %s", state.metadata.get("version"))
        except Exception as exc:  # noqa: BLE001 - surfaced via /health instead of crashing
            state.load_error = f"{type(exc).__name__}: {exc}"
            log.error("model not loaded: %s", state.load_error)
        state.logger = PredictionLogger(log_path or None)
        yield

    app = FastAPI(title="FactLens", version=__version__, lifespan=lifespan,
                  description="Style-based fake-news scoring with exact per-word explanations.")
    app.state.factlens = state

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > MAX_REQUEST_BYTES:
            return JSONResponse({"detail": f"request body larger than {MAX_REQUEST_BYTES} bytes"}, status_code=413)
        return await call_next(request)

    def require_model() -> FactLensModel:
        if state.model is None:
            raise HTTPException(503, detail=f"model not loaded: {state.load_error}")
        return state.model

    def predict_one(req: PredictRequest) -> PredictResponse:
        model = require_model()
        t0 = time.perf_counter()
        doc = model.prepare(req.text, req.title)
        tfidf = model.pipeline[0]
        stats = text_stats(tfidf, doc)
        if stats["n_tokens"] == 0:
            raise HTTPException(422, detail="no scorable words left after cleaning (only markup, URLs or stop words?)")
        prob = float(model.proba_docs([doc])[0])
        label = "FAKE" if prob >= model.threshold else "REAL"

        ref = state.metadata.get("reference_stats", {})
        warnings = []
        if ref and stats["n_tokens"] < ref.get("n_tokens_p05", 0):
            warnings.append(
                f"short input ({stats['n_tokens']} content words; 95% of training articles have more than "
                f"{ref['n_tokens_p05']:.0f}). Scores on short claims are unreliable."
            )
        if ref and stats["oov_rate"] > ref.get("oov_rate_p95", 1.0):
            warnings.append(f"{stats['oov_rate']:.0%} of words are outside the training vocabulary.")

        explanation = Explanation(**explain_document(model, doc, req.top_k)) if req.explain else None
        topic = None
        if model.topics is not None:
            topic = Topic(**model.topics.describe(int(model.topics.assign(tfidf.transform([doc]))[0])))
        version = state.metadata.get("version", "unknown")
        state.logger.log(model_version=version, text=req.text, prob_fake=prob, label=label,
                         n_tokens=stats["n_tokens"], oov_rate=stats["oov_rate"],
                         latency_ms=(time.perf_counter() - t0) * 1000)
        return PredictResponse(label=label, prob_fake=round(prob, 6), threshold=model.threshold,
                               model_version=version, explanation=explanation, topic=topic, warnings=warnings)

    @app.get("/health", response_model=Health)
    def health():
        ok = state.model is not None
        body = Health(status="ok" if ok else "model_not_loaded", model_loaded=ok,
                      model_version=state.metadata.get("version") if ok else None)
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    @app.get("/model")
    def model_info():
        require_model()
        md = state.metadata
        keep = ("version", "created_utc", "model_name", "cleaning_version", "threshold", "scikit_learn", "model_sha256")
        metrics = md.get("metrics", {})
        return {
            **{k: md.get(k) for k in keep},
            "test_metrics": metrics.get("test"),
            "cross_dataset_liar": metrics.get("cross_dataset_liar"),
            "model_card_md": md.get("model_card_md"),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        return predict_one(req)

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest):
        return BatchResponse(results=[predict_one(item) for item in req.items])

    @app.get("/monitoring/drift")
    def drift(last: int = 1000):
        require_model()
        if state.logger.path is None:
            raise HTTPException(404, detail="prediction logging is disabled")
        return drift_report(read_log(state.logger.path, last=last), state.metadata.get("reference_stats", {}))

    return app


app = create_app()
