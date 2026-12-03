# FactLens API image.
#   make train            # writes artifacts/<version>/ and artifacts/LATEST
#   docker build -t factlens-api .
#   docker run -p 8000:8000 factlens-api
# If artifacts/ is absent the image still builds; mount a model at /app/artifacts
# (docker-compose does) or /health returns 503 until one is provided.

# Stage 1: pick up artifacts/ only if it exists (a plain COPY would fail when it does not).
FROM python:3.12-slim AS context
COPY . /ctx
RUN mkdir -p /ctx/artifacts

# Stage 2: runtime.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FACTLENS_ROOT=/app \
    FACTLENS_MODEL=latest \
    FACTLENS_PREDICTION_LOG=/app/logs/predictions.jsonl
WORKDIR /app

# dependencies first so code edits do not invalidate the pip layer
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[api]" && useradd --create-home --uid 10001 factlens && mkdir -p /app/logs \
    && chown factlens /app/logs

COPY --from=context /ctx/artifacts ./artifacts

USER factlens
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "factlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
