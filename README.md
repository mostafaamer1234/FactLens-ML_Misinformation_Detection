# FactLens: leakage-audited fake-news style classifier

![CI](https://github.com/mostafaamer1234/FactLens-ML_Misinformation_Detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

FactLens classifies news articles as FAKE or REAL with TF-IDF features and a linear
model, explains every prediction word by word, and groups articles into K-Means topic
clusters. Its main lesson is about evaluation: on the popular Kaggle/ISOT dataset a
model scores ~99% by recognising the *publisher* (every REAL article is a Reuters wire
story), not by judging the content. This repo measures that shortcut, removes what can
be removed, and reports honest numbers, including a cross-dataset test where the model
is close to chance.

- **[RESULTS.md](RESULTS.md)**: every measured number, before vs after the leakage fixes.
- **[UPGRADE.md](UPGRADE.md)**: what changed and why, tradeoffs, and how to explain it.
- **Live demo (earlier Flask model):** [factlens-mostafa.vercel.app](https://factlens-mostafa.vercel.app)

## Headline numbers

| Evaluation | Result |
|---|---|
| Original README (raw text, duplicates, random split) | accuracy 0.9914, F1 0.9917 |
| One-line rule "no `(Reuters)` in the text -> FAKE", raw text | macro-F1 0.9965 |
| Same rule after cleaning (equals always-FAKE) | macro-F1 0.2874 |
| Cue-only model (20 style features), raw -> cleaned | macro-F1 0.9996 -> 0.8264 |
| **This model, in-dataset** (cleaned, deduplicated, unseen months, n=7440) | **F1 0.9863, ROC-AUC 0.9991**, Brier 0.0093 |
| **This model on LIAR** (PolitiFact claims, n=1016) | **macro-F1 0.4606, ROC-AUC 0.5358** (95% CI [0.4989, 0.5708]) |
| LIAR baselines: always-FAKE / same pipeline trained on LIAR | macro-F1 0.3537 / 0.5968 |

Selected model: `linear_svm` `{'clf__C': 1.6, 'tfidf__ngram_range': [1, 2]}` (from logistic regression, linear SVM and
Complement NB, 5-fold month-grouped CV), Platt-calibrated.

The in-dataset score stays high because Reuters and the partisan sites write
differently; cleaning removes markup and typography fingerprints, not writing style.
The cross-dataset row is the one to quote when asked whether this detects misinformation.

## Pipeline

```
data/Fake.csv, data/True.csv (Git LFS)          data/external/liar (downloaded, sha256-checked)
        |                                                   |
 data.load_isot        schema check, quarantine bad rows    |
 cleaning.build_document  strip datelines, credits, embeds, |
                        tags, typography (title and body    |
                        cleaned separately)                 |
 dedup.deduplicate     exact hash + MinHash LSH near-dups,  |
                        BEFORE any split                    |
 splits.holdout        month-grouped (headline) / stratified|
 leakage.audit         cue-only, rule and metadata baselines|
 modeling.select_model LogReg / linear SVM / ComplementNB x |
                        n-gram x regularisation, 5-fold     |
                        month-grouped CV                    |
 modeling.fit_platt    calibration on out-of-fold scores    |
 metrics               acc, P, R, F1, macro-F1, ROC-AUC,    |
                        PR-AUC, Brier, ECE, bootstrap CIs --+--> cross-dataset evaluation
 explain / topics      exact per-word contributions; LSA + K-Means topics
 registry              artifacts/<version>/ model + card + metrics + reference stats + sha256
 api / monitoring      FastAPI, input limits, hashed prediction log, drift (PSI, OOV, length)
```

## Quickstart

```bash
make venv          # .venv with the package (+ API and dev extras) and the demo's requirements
make data          # git lfs pull (ISOT) + download LIAR
make train         # model selection, calibration, evaluation -> artifacts/<version>/
make audit         # leakage audit -> reports/leakage_audit.{json,md}
make experiments   # before/after ablation -> reports/experiments.{json,md}
make test          # full suite; no data or network needed
make serve         # http://127.0.0.1:8000/docs
```

Without `make`: `pip install -e ".[api,dev]"`, then `factlens train`, `factlens audit`,
`factlens experiments --use-selected`, `factlens serve`. Seeds are fixed (`SEED = 42`).
`make train` runs the grid search on 4 workers by default; single-threaded it took about 15 minutes on a laptop.

## API

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"title": "Senate passes budget", "text": "Lawmakers approved the spending plan on Tuesday ...", "top_k": 5}'
```

Response: `label`, calibrated `prob_fake`, `threshold`, `model_version`, an exact
explanation (`toward_fake` / `toward_real` term contributions to the log-odds, summing
with `intercept` to `logit`), the nearest `topic` with its share of FAKE articles in
training, `warnings` (short input, unfamiliar vocabulary) and a `disclaimer`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | 200 with model version, or 503 if no model loaded |
| `GET /model` | model card, test and cross-dataset metrics, checksum |
| `POST /predict` | one article (text <= 50,000 chars, title <= 1,000) |
| `POST /predict/batch` | up to 32 articles |
| `GET /monitoring/drift` | PSI of scores, OOV rate, length vs the training reference |

Bodies over 512 KB get 413; invalid fields 422; text with no scorable words 422.

## Docker

```bash
make train && docker build -t factlens-api . && docker run -p 8000:8000 factlens-api
docker compose up --build     # mounts ./artifacts read-only and writes ./logs
```

The image bakes in `artifacts/` when present and still builds without it (then mount a
model). It runs as a non-root user with a health check.

## Monitoring

Each prediction appends a JSON line to `logs/predictions.jsonl` with a SHA-256 of the
input (never the text), length, out-of-vocabulary rate, score and latency.
`factlens drift` (or `GET /monitoring/drift`) compares recent predictions with reference
statistics saved at training time: score PSI (0.1 warn, 0.25 alert), mean OOV rate vs
the training 95th percentile, and median length vs the training 5-95% range.

## Tests

`pytest -q` runs unit tests for every pipeline step, leakage regression tests (a
synthetic dataset whose only signal is publisher cues must fall to chance after
cleaning; predictions must not change when a dateline, credit line, embed or curly
quotes are added), API contract and limit tests, artifact checksum tests, and the
legacy demo tests. Checks against the real CSVs run only when `data/` holds them.
CI runs lint, the suite and a Docker build.

## Repository layout

```
src/factlens/      the package (data, cleaning, dedup, leakage, splits, modeling, metrics,
                   explain, topics, registry, monitoring, pipeline, api, cli)
tests/             unit/, api/, legacy/ (Flask demo)
reports/           generated metrics, audit and ablation (committed, small)
artifacts/         trained models (gitignored; `make train`)
webapp/, api/, models/, text_cleaning.py, vercel.json, requirements.txt
                   the original Flask demo deployed on Vercel (unchanged)
train_models.py, analysis/leakage_study.py
                   the original trainer and the Nov-2026 leakage study (kept for reference)
```

## Data

- **ISOT / Kaggle "Fake and Real News"**, 23,481 FAKE and 21,417 REAL articles,
  2015-2018 US politics ([Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset));
  stored here with Git LFS.
- **LIAR** (Wang, 2017), 12.8k PolitiFact statements; binary mapping: pants-fire, false,
  barely-true -> FAKE; true, mostly-true -> REAL; half-true dropped. Downloaded by
  `factlens download-liar` from the authors' public URL.

## Credits

Originally a two-person course project (CMPSC 445) by Avik Bhuiyan and Mostafa Amer.
The leakage audit and this production upgrade are by Mostafa Amer.
