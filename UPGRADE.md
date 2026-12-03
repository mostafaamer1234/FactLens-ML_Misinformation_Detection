# UPGRADE: from class project to a production-style ML service

This branch (`production-upgrade`) turns FactLens from a single training script plus a
Flask demo into a tested Python package (`src/factlens`) with a leakage audit, cross-
validated model selection, calibrated probabilities, a FastAPI service, Docker, and
monitoring hooks. All numbers quoted here and in [RESULTS.md](RESULTS.md) come from
files in `reports/`, written by the code on this branch. Nothing is rounded up.

The deployed Vercel demo (`webapp/`, `api/`, `models/*.joblib`, `text_cleaning.py`,
`requirements.txt`, `vercel.json`) is **unchanged** and still serves the Nov-2026 model.
`.vercelignore` now excludes the new package so a redeploy builds exactly as before.

---

## 1. The leakage story, plainly

**What the original number measured.** The ISOT / Kaggle "Fake and Real News" data
was built from two kinds of source: every REAL article is a Reuters wire story, every
FAKE article comes from a handful of partisan sites. So anything that identifies the
*publisher* also identifies the *label*. The original model reached 99.14% accuracy
(99.17% F1; the resume called the accuracy "F1"). A single rule, "no `(Reuters)` in the
text means FAKE", scored 0.995 macro-F1 in the Nov-2026 study, slightly better than the
model. The model's top REAL features were `reuters`, `said`, `washington reuters`.

**How many fingerprints there are.** Share of article *bodies* (the `text` column of the
raw CSVs) containing each cue:

| Cue | FAKE | REAL | Where it comes from |
|---|---|---|---|
| `(Reuters)` | 0.000 | 0.992 | wire dateline |
| capital-letter dateline (`WASHINGTON (Reuters) -`, `LONDON -`) | 0.000 | 0.911 | wire dateline |
| curly quotes `’ “` | 0.000 | 0.505 | Reuters typography |
| sentences glued together (`enough.Photo`) | 0.844 | 0.005 | the FAKE scraper |
| broken contractions (`don t`) | 0.688 | 0.094 | the FAKE scraper dropped apostrophes |
| "Featured image" credit | 0.348 | 0.000 | FAKE site boilerplate |
| word `via` | 0.477 | 0.022 | credit lines |
| year glued to the next sentence (`2017Trump`) | 0.201 | 0.000 | FAKE tweet embeds |
| bare links (`bit.ly/...`, `site.com/...`) | 0.226 | 0.010 | embeds, credits |
| `said on Tuesday` etc. | 0.008 | 0.366 | Reuters house style |

(`reports/leakage_audit.md` has the same cues on title + body for the deduplicated
split, raw vs cleaned. Headlines change one number: FAKE *titles* use curly quotes, so
on title + body the curly-quote share is similar for both classes.) Metadata is worse: `subject` takes values that
never overlap between classes, and publication dates differ (2015 is all FAKE; from
Sep 2017 on 87-89% of deduplicated articles are REAL). Neither column is a model input; the audit
scores them only to show how much shortcut is available.

**A bug in the first fix.** The Nov-2026 cleaner ran one regex,
`^.{0,120}?\(reuters\)\s*-\s*`, over `title + " " + text`. Because the headline sits
before the dateline, the lazy match deleted the **headline of 94% of REAL articles**
(measured on the first 2,000 rows) and **0% of FAKE headlines**. The "fix" created a
new class asymmetry: REAL documents were systematically shorter and headline-less.
Cleaning v2 cleans title and body separately; a regression test
(`test_legacy_cleaner_deleted_real_headlines_regression`) pins this.

**Duplicates.** 5,573 FAKE rows are exact title+text duplicates. With a random split,
copies sit on both sides, so part of the test score is memorisation. v2 removes
duplicates once, before any split: after validation and cleaning, 5,879 exact
duplicates (cleaning makes credit-line variants identical) and 106 further
near-duplicates (MinHash LSH, Jaccard >= 0.8) were removed, plus 2 rows whose duplicate
cluster had both labels. 44,255 validated rows became 38,268.

**Iterating with the audit.** Cleaning reached v2.2 in three passes, each driven by
evidence from the pipeline itself rather than by guessing. Each pass used training-side
diagnostics only (coefficients of a model fitted on the training split, token purity on
the training split), never test-set scores, so the test numbers were not tuned:
1. v2.0: the cues in the table above, and title/body separation.
2. v2.1: the trained model's strongest REAL terms included `bit ly` (Reuters factbox
   links without `https://`), so scheme-less links are stripped.
3. v2.2: the audit's list of label-pure frequent tokens contained `2017the`, a year
   glued to the next sentence in FAKE tweet embeds that lack a leading dash; also
   `source link` boilerplate.
Terms such as `said`, weekday names, `edt` and `nov` remain in the top REAL features.
They are Reuters *writing style* (attribution, timestamps, date abbreviations), not
markup, and removing words the model is allowed to read would be over-fitting the
cleaner to the test. They are reported, not removed.

**What the fixes do and do not achieve.** The fixes remove *markup and typography*
fingerprints, which a regex can see. They cannot remove *style*: Reuters writes
"said on Tuesday" and "U.S. President Donald Trump"; the partisan sites write "just",
"watch", "GOP". So the in-dataset score stays high. The honest test of whether the model
learned anything about misinformation is a different dataset, LIAR (PolitiFact claims
with fact-check labels), where it is close to chance. See RESULTS.md.

**The numbers in one paragraph** (all from `reports/`, see RESULTS.md):
on raw text the one-line `(Reuters)` rule scores 0.9965 macro-F1 and a cue-only model
on 20 style features 0.9996. After cleaning, the rule falls to the always-FAKE score
(0.2874) and the cue-only model to 0.8264. The selected model (linear SVM, C=1.6,
unigrams + bigrams, Platt-calibrated) scores F1 0.9863 (95% CI 0.9832-0.9892) and
ROC-AUC 0.9991 on 7,440 articles from months it never saw, Brier 0.0093. On LIAR test
claims it scores macro-F1 0.4606 and ROC-AUC 0.5358 (95% CI 0.4989-0.5708, which
includes chance), against 0.3537 for always-FAKE and 0.5968 for the same pipeline
trained on LIAR.

---

## 2. What changed, step by step

| Step | Before | After | Why |
|---|---|---|---|
| Loading | `pd.read_csv`, `fillna("")` | `data.validate_isot_frame`: required columns, string types, quarantine of empty bodies (630 FAKE), unparseable dates (10 FAKE), bodies > 50k chars (2), with a per-reason count; LFS-pointer detection | Silent fill-ins hide data problems; counted drops go in the model card |
| Cleaning | one regex over title + body | `cleaning.build_document`: title and body cleaned separately; typography normalised; datelines, credits, embeds, tags, boilerplate removed; same function in training and serving | See section 1 |
| Dedup | none in the trainer | exact (normalised SHA-1) + near (MinHash LSH) before splitting; label-conflict clusters dropped | Duplicates across the split inflate the score |
| Split | random 70/15/15, validation set unused | headline: **month-grouped** holdout (whole publication months unseen), stratified; plus the random stratified split for comparison | A month is a news cycle; grouping stops the same story appearing on both sides |
| Model selection | GridSearch over LR only, 3-fold | logistic regression, linear SVM, Complement NB, each with an n-gram and regularisation grid, on identical 5-fold month-grouped CV folds; F1 primary, ROC-AUC / PR-AUC / accuracy logged; grids widened after a first run picked C on the grid edge | A fair comparison needs identical folds; grouping inside CV too |
| Probabilities | raw LR output | Platt scaling fitted on out-of-fold training scores | Calibrated scores; works for SVM too; keeps explanations exact |
| Metrics | accuracy, P/R/F1 | + macro-F1, ROC-AUC, PR-AUC, Brier, log loss, ECE, reliability table, bootstrap 95% CIs | ROC-AUC was on the resume but never computed |
| Explanations | coef x tf-idf in the Flask app | `explain.explain_document`: exact decomposition of the *calibrated* log-odds, tested to sum to the logit | Same idea, now verified |
| Topics | PCA on a densified matrix, K=6 by hand, FAKE-only | own 20k-term TF-IDF, TruncatedSVD (50 float32 components) on the sparse matrix, cosine K-Means, K by silhouette, fitted on all training articles, FAKE share per cluster | PCA needed ~1.8 GB dense; sharing the classifier's 200k-term space made the artifact 91 MB (80 MB of SVD components); now ~9 MB |
| Artifacts | loose joblib files in git | `artifacts/<version>/` with model, metadata (sha256, library versions), metrics, reference stats, model card; checksum verified on load | Versioning and reproducibility; big binaries out of git |
| Serving | Flask form endpoint | FastAPI with pydantic schemas, size limits, `/health`, `/model`, `/predict`, `/predict/batch`, `/monitoring/drift` | Typed contract, validation, operability |
| Monitoring | none | hashed JSONL prediction log; drift report: score PSI, OOV rate, length vs training reference | Label-free signals that tell you when to re-label |
| Packaging | `sys.path` hacks | `pyproject.toml`, src layout, `factlens` CLI, Makefile, Dockerfile, compose | One way to install and run |
| Tests/CI | 5 tests | unit tests per step, leakage regression tests, API tests, real-data checks (skipped without data), legacy demo tests; CI lints, tests, builds the image | |

---

## 3. Design choices and tradeoffs

- **Blocklist cleaning vs. a learned debiasing method.** A regex blocklist is
  transparent and testable, and each pattern is justified by a measured cue. It only
  removes what we measured. Alternatives (adversarial training against a publisher
  classifier, or training on several datasets) remove more but are harder to explain;
  multi-dataset training is the right next step.
- **Dropping near-duplicates vs. keeping them and grouping.** Dropping is simpler and
  makes every later metric count each story once. The cost: some information is lost
  where a re-post differs meaningfully. At 104 near-duplicates beyond exact ones, the
  cost is negligible.
- **Month as the grouping key.** ISOT has no author or outlet column for REAL (all
  Reuters) and `subject` is label-pure, so month is the only usable key. Because class
  balance varies a lot by month, the grouped test set's FAKE share differs from the
  overall data; that is reported, and stratification limits it.
- **Linear models only.** Every candidate is linear in TF-IDF, so explanations are
  exact and the model is ~MBs, CPU-only, millisecond latency. A transformer would
  likely transfer better across datasets but costs explainability and serving cost; it
  would be judged on the LIAR number, not on ISOT.
- **Platt vs. isotonic calibration.** Platt has two parameters, is stable with
  near-separable scores, and is affine in the score, which keeps the per-word
  explanation exact. Isotonic is more flexible but piecewise-constant and needs more
  data.
- **Selection by F1.** F1 for FAKE matches the original objective. ROC-AUC and PR-AUC
  are logged per candidate; in a near-separable problem they rank candidates similarly.
- **Prediction logs store a hash, not the text.** Enough to deduplicate and count, no
  user content at rest. The tradeoff is that you cannot re-label logged inputs; a real
  deployment would add an opt-in sample store.
- **What is still not solved.** The model separates Reuters style from partisan-site
  style. That is a useful demonstration of leakage auditing, not a misinformation
  detector; the API and model card say so.

---

## 4. How to explain this in an interview

**30 seconds.** "FactLens is a TF-IDF plus linear-model fake-news classifier. On the
Kaggle data it scored 99%, and I showed that was mostly a publisher shortcut: every real
article is Reuters, and a one-line `(Reuters)` rule scores 0.9965 macro-F1. I rebuilt it as a
pipeline that validates the data, removes duplicates before splitting, strips publisher
and typography cues, audits what's left with cue-only baselines, selects among three
linear models with month-grouped cross-validation, calibrates, and serves through
FastAPI in Docker with drift monitoring. In-dataset it is still 0.986 F1 because
writing style differs by outlet; on fact-checked PolitiFact claims its ROC-AUC is 0.54,
with a confidence interval that includes chance, and the model card says exactly that."

**Questions to expect, and short answers.**

- *Why do you not trust 99%?* A baseline that can't read the story gets the same score.
  I always build a dumb baseline and an out-of-distribution test before believing a
  metric.
- *What is a cue-only baseline?* A model given only non-content features (dateline,
  quote style, credit lines, metadata). If it rivals the real model, the real model's
  score is measuring those cues. On cleaned text the markup rules collapse; the
  residual gap is writing style. (Exact numbers: RESULTS.md.)
- *Why dedup before splitting?* Otherwise copies straddle the split and the test set
  partly measures memorisation. Exact dups via a normalised hash; near dups via MinHash
  LSH: Jaccard on word 5-shingles estimated by 128 min-hashes, banded 16x8 so only
  likely pairs are compared.
- *Why group by month?* Stories about the same event cluster in time. A random split
  puts Monday's and Tuesday's versions of one story on both sides.
- *Why Platt scaling and how is it fitted?* On out-of-fold scores from the training
  folds, never the test set. Two parameters, monotonic (ROC-AUC unchanged), affine (the
  per-word contributions still add up exactly to the calibrated log-odds).
- *How do the explanations work?* For a linear model, calibrated log-odds =
  a(w.x + b) + c, so each word's share is a * w_i * x_i: exact, not sampled like
  LIME/SHAP. Caveat: TF-IDF rows are L2-normalised, so adding a word changes the others.
- *What do the K-Means clusters add?* Topic context, with the training FAKE share per
  topic, which itself exposes topic/label correlation. They don't explain the verdict.
- *How would you monitor it?* PSI of the score distribution, out-of-vocabulary rate and
  input length against the test-time reference, all label-free; when they move, label
  a sample. Logs store hashes only.
- *What would you do next?* Train on several sources (ISOT + LIAR + FakeNewsNet) with
  source-held-out evaluation, try a fine-tuned transformer judged by cross-dataset
  macro-F1, and reframe the product as claim extraction + evidence retrieval.
- *Finance-data link.* Same trap in finance data: a field that separates classes because of
  how data was collected (a vendor ID only on one transaction type, an ERP export
  format). Same remedy: cue-only baselines, group-aware splits (by customer or
  period), and a test on a new customer's data.

**Things to say carefully.** It was a two-person class project originally; the Nov-2026
audit and this upgrade are the parts to describe in first person. Docker, ROC-AUC,
calibration and the FastAPI service exist only on this branch; the live Vercel demo
still runs the earlier Flask model.
