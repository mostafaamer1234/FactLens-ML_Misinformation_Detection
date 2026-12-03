# FactLens v2. `make help` lists targets. Override the interpreter with PY=...
PY ?= .venv/bin/python
JOBS ?= 4

.PHONY: help venv data audit train experiments reproduce test lint serve drift docker-build docker-up clean

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

venv: ## create .venv and install the package with API and dev extras
	python3.12 -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt -e ".[api,dev]"

data: ## fetch ISOT from Git LFS and download LIAR (free, public)
	git lfs pull --include "data/Fake.csv,data/True.csv"
	$(PY) -m factlens download-liar

audit: ## leakage audit: cue-only baselines on raw vs cleaned text -> reports/leakage_audit.*
	$(PY) -m factlens audit

train: ## model selection with CV, calibration, evaluation -> artifacts/<version>/, reports/train_metrics.json
	$(PY) -m factlens train --n-jobs $(JOBS)

experiments: ## before/after ablation with the selected model -> reports/experiments.*
	$(PY) -m factlens experiments --use-selected

reproduce: data train audit experiments ## everything behind RESULTS.md

test: ## full test suite (no data or network needed; real-data checks run when data/ is present)
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

serve: ## run the API locally on :8000 (docs at /docs)
	$(PY) -m factlens serve

drift: ## drift report for logs/predictions.jsonl against the latest model
	$(PY) -m factlens drift

docker-build:
	docker build -t factlens-api .

docker-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info src/*.egg-info
