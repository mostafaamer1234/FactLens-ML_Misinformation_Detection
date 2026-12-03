# RESULTS

Every number below is copied by script from JSON written by the code on this branch
(`reports/train_metrics.json`, `reports/leakage_audit.json`, `reports/experiments.json`,
`reports/liar_bootstrap.json`, `reports/reliability.json`), shown to 4 decimal places.
Model artifact: `20261203-020543-732c818`. Seed 42. Positive class = FAKE. Reproduce with
`make reproduce` (about 30 minutes single-threaded on a laptop, after `make data`).

## 1. Headline

| What | Metric | Value |
|---|---|---|
| Original README (Dec 2025 model, raw text, duplicates, random split) | accuracy / F1 | 0.9914 / 0.9917 |
| **This model, in-dataset** (cleaned, deduplicated, month-grouped test, n=7440) | F1 (FAKE) | **0.9863** (95% CI [0.9832, 0.9892]) |
| | ROC-AUC | **0.9991** (95% CI [0.9987, 0.9994]) |
| **Cue-only baseline, raw text** (one rule: no `(Reuters)` -> FAKE) | macro-F1 | **0.9965** |
| Cue-only baseline, cleaned text (same rule) | macro-F1 | 0.2874 (= always-FAKE) |
| Cue-only logistic regression on 20 style features, raw -> cleaned | macro-F1 | 0.9996 -> 0.8264 |
| **Cross-dataset: LIAR test** (PolitiFact claims, n=1016) | macro-F1 | **0.4606** (95% CI [0.4287, 0.4893]) |
| | ROC-AUC | **0.5358** (95% CI [0.4989, 0.5708]) |
| LIAR test, always predict FAKE | macro-F1 | 0.3537 |
| LIAR test, same pipeline trained on LIAR train | macro-F1 / ROC-AUC | 0.5968 / 0.6426 |

**Reading it.** In-dataset, the model still separates the classes almost perfectly after
removing every publisher fingerprint we could measure. That is not evidence of
misinformation detection: on fact-checked claims from another source its ranking is
indistinguishable from chance (the ROC-AUC interval includes 0.5) and its macro-F1 sits
between always-FAKE (0.3537) and a model trained on LIAR itself
(0.5968). It labels 79.2% of all LIAR
statements FAKE (true FAKE share 55.6%).

## 2. Data after validation, cleaning and dedup

| Step | Count |
|---|---|
| FAKE rows in / kept after validation | 23481 / 22839 (dropped: empty body (title only) 630, body longer than 50000 chars 2, unparseable date 10) |
| REAL rows in / kept after validation | 21417 / 21416 (dropped: empty body (title only) 1) |
| Exact duplicates removed (after cleaning) | 5879 |
| Near-duplicates removed (MinHash LSH, Jaccard >= 0.8) | 106 |
| Rows in duplicate clusters with both labels (dropped) | 2 |
| Final rows | 38268 (FAKE 17385, REAL 20883) |
| Month-grouped split | train 30828, test 7440 (test months: 2015-09, 2015-12, 2016-05, 2016-09, 2016-11, 2017-10, 2018-02; FAKE share in test 0.4032) |

## 3. Model selection (5-fold month-grouped CV on the training split)

Best configuration per candidate (mean +- std over folds):

| Model | Params | CV F1 | CV ROC-AUC | CV PR-AUC | CV accuracy |
|---|---|---|---|---|---|
| linear_svm | `{'clf__C': 6.4, 'tfidf__ngram_range': [1, 2]}` | 0.9858 +- 0.0018 | 0.9984 | 0.9983 | 0.9867 |
| logreg | `{'clf__C': 256.0, 'tfidf__ngram_range': [1, 2]}` | 0.9837 +- 0.0023 | 0.9981 | 0.9979 | 0.9850 |
| complement_nb | `{'clf__alpha': 0.003, 'tfidf__ngram_range': [1, 2]}` | 0.9464 +- 0.0008 | 0.9867 | 0.9872 | 0.9486 |

**Selected:** `linear_svm` with `{'clf__C': 1.6, 'tfidf__ngram_range': [1, 2]}`, CV F1 0.9854 +- 0.0020.
It is within 0.001 of the best configuration, so the tie-break picks it (stronger
regularisation; the fold std is about 0.002, so the gap is noise). The full 30-row
leaderboard is in `reports/train_metrics.json`. Caveat: the best logistic-regression
C (256) and Complement NB alpha (0.003) sit on their grid edges. Logistic regression
trails the SVM by about one fold standard deviation (0.0020 CV F1) and Complement NB by
almost 0.04, and the logistic-regression curve is flat at the top
(C=64 -> 256 changes CV F1 by less than 0.0002), so a wider grid is unlikely to change
the choice. Search time: 632 s single-threaded.

## 4. In-dataset test metrics (month-grouped holdout, n=7440)

| Metric | Value |
|---|---|
| accuracy | 0.9890 |
| precision (FAKE) | 0.9870 |
| recall (FAKE) | 0.9857 |
| F1 (FAKE) | 0.9863 (95% CI [0.9832, 0.9892]) |
| macro-F1 | 0.9885 (95% CI [0.9860, 0.9910]) |
| ROC-AUC | 0.9991 (95% CI [0.9987, 0.9994]) |
| PR-AUC (average precision) | 0.9987 |
| Brier score | 0.0093 |
| log loss | 0.0352 |
| expected calibration error (10 bins) | 0.0027 |
| confusion matrix | TN 4401, FP 39, FN 43, TP 2957 |

**Calibration.** The linear SVM outputs margins, not probabilities. Passing the margin
through a plain sigmoid gives Brier 0.0614 and ECE 0.2177
(badly *under*-confident); Platt scaling fitted on out-of-fold training scores
(a = 6.6735, b = 0.2321) gives Brier 0.0093 and ECE 0.0027.

Reliability (calibrated), test set:

| P(FAKE) bin | n | mean predicted | observed FAKE rate |
|---|---|---|---|
| 0.0-0.1 | 4293 | 0.0042 | 0.0035 |
| 0.1-0.2 | 76 | 0.1425 | 0.1447 |
| 0.2-0.3 | 25 | 0.2422 | 0.1200 |
| 0.3-0.4 | 25 | 0.3558 | 0.1600 |
| 0.4-0.5 | 25 | 0.4412 | 0.4000 |
| 0.5-0.6 | 19 | 0.5421 | 0.5789 |
| 0.6-0.7 | 20 | 0.6512 | 0.7000 |
| 0.7-0.8 | 22 | 0.7417 | 0.7273 |
| 0.8-0.9 | 49 | 0.8594 | 0.8980 |
| 0.9-1.0 | 2886 | 0.9966 | 0.9951 |

These probabilities are calibrated for this test distribution (40.3% FAKE). At a
realistic prevalence of misinformation (a few percent) precision would be far lower, and
on out-of-domain text they are not calibrated at all (LIAR Brier 0.3608).

## 5. Before vs after: ablation of each fix

Same model configuration (`linear_svm`, `{'clf__C': 1.6, 'tfidf__ngram_range': [1, 2]}`) under each
condition, Platt-calibrated on 3-fold out-of-fold training scores. Rows A-C use a random
stratified 80/20 split; D uses the month-grouped split. Test sets differ in size because
dedup removes rows. C0 is the Nov-2026 cleaner that the live demo still uses.
Row A uses the selected SVM on raw text, so it is not the original README model
(logistic regression, 70/15/15 split, length filter); it isolates the data fixes.

### In-dataset test metrics

| Setup | n | accuracy | precision | recall | f1 | macro_f1 | roc_auc | pr_auc | brier |
|---|---|---|---|---|---|---|---|---|---|
| A. original: raw text, no dedup, random split | 8851 | 0.9983 | 0.9987 | 0.9980 | 0.9984 | 0.9983 | 0.9999 | 1.0000 | 0.0015 |
| B. + exact & near-duplicate removal | 7655 | 0.9962 | 0.9968 | 0.9948 | 0.9958 | 0.9962 | 0.9999 | 0.9998 | 0.0030 |
| C0. + legacy Nov-2026 cleaner (strip_artifacts) | 7653 | 0.9916 | 0.9916 | 0.9899 | 0.9908 | 0.9916 | 0.9992 | 0.9985 | 0.0067 |
| C. + cleaning v2 (this upgrade) | 7654 | 0.9868 | 0.9870 | 0.9839 | 0.9855 | 0.9867 | 0.9989 | 0.9988 | 0.0096 |
| D. + month-grouped split (headline) | 7440 | 0.9890 | 0.9870 | 0.9857 | 0.9863 | 0.9885 | 0.9991 | 0.9987 | 0.0093 |

### Cue-only baselines on the same test split (macro-F1 / ROC-AUC)

The bare-dateline rule is a negative control: REAL datelines always name Reuters, so a
dateline *without* an agency never occurs in REAL text and the rule carries no signal.

| Setup | no-(Reuters) rule | no-bare-CAPS-dateline rule (control) | cue-only LR | subject only | date only |
|---|---|---|---|---|---|
| A. original: raw text, no dedup, random split | 0.9955 / 0.9953 | 0.3403 / 0.4994 | 0.9998 / 1.0000 | 1.0000 / 1.0000 | 0.7353 / 0.7939 |
| B. + exact & near-duplicate removal | 0.9954 / 0.9958 | 0.3124 / 0.5000 | 0.9995 / 1.0000 | 1.0000 / 1.0000 | 0.7229 / 0.7917 |
| C0. + legacy Nov-2026 cleaner (strip_artifacts) | 0.3124 / 0.5000 | 0.3123 / 0.4997 | 0.9922 / 0.9993 | 1.0000 / 1.0000 | 0.7235 / 0.7920 |
| C. + cleaning v2 (this upgrade) | 0.3124 / 0.5000 | 0.3124 / 0.5000 | 0.8285 / 0.9174 | 1.0000 / 1.0000 | 0.7230 / 0.7914 |
| D. + month-grouped split (headline) | 0.2874 / 0.5000 | 0.2874 / 0.5000 | 0.8264 / 0.9243 | 1.0000 / 1.0000 | 0.7585 / 0.8139 |

### Cross-dataset: LIAR test split

| Setup | macro-F1 | ROC-AUC | F1 (FAKE) | predicted FAKE rate (all LIAR) |
|---|---|---|---|---|
| A. original: raw text, no dedup, random split | 0.3742 | 0.5401 | 0.6957 | 0.9684 |
| B. + exact & near-duplicate removal | 0.3885 | 0.5436 | 0.6942 | 0.9492 |
| C0. + legacy Nov-2026 cleaner (strip_artifacts) | 0.5004 | 0.5514 | 0.6627 | 0.7776 |
| C. + cleaning v2 (this upgrade) | 0.4528 | 0.5344 | 0.6537 | 0.8087 |
| D. + month-grouped split (headline) | 0.4606 | 0.5358 | 0.6507 | 0.7920 |

Reference on LIAR test: always-FAKE macro-F1 0.3537; same pipeline trained on LIAR train: macro-F1 0.5968, ROC-AUC 0.6426.

### Strongest REAL-side terms per setup

- A. original: raw text, no dedup, random split: reuters, said, washington reuters, reuters president, president donald, wednesday, york reuters, nov, washington, tuesday
- B. + exact & near-duplicate removal: reuters, said, washington reuters, president donald, reuters president, york reuters, tuesday, nov, washington, wednesday
- C0. + legacy Nov-2026 cleaner (strip_artifacts): said, president donald, wednesday, tuesday, thursday, nov, friday, president barack, republican, monday
- C. + cleaning v2 (this upgrade): said, president donald, edt, tuesday, wednesday, thursday, president barack, nov, est, friday
- D. + month-grouped split (headline): said, president donald, wednesday, edt, tuesday, thursday, est, friday, president barack, nov

**What the ablation shows.**
- Dedup alone moves in-dataset F1 only slightly (A -> B); the shortcut, not memorisation,
  carries the score.
- Removing publisher cues drops the `(Reuters)` rule to the always-FAKE score and the
  cue-only model from ~1.0 to ~0.83 macro-F1, while the TF-IDF model stays near 0.99.
  The remaining ~0.83 comes from style features the cleaner deliberately keeps or the
  TF-IDF model cannot see (weekday attribution, capitalisation, exclamation rate,
  contraction use, length).
- The legacy Nov-2026 cleaner (C0) already defeats the `(Reuters)` rule, but the
  cue-only model still scores 0.9922 macro-F1 on its output: curly quotes, non-breaking
  spaces, glued sentences, tweet embeds and `via` survive it. Cleaning v2 normalises the
  typography and removes that markup (cue-only 0.8285), and in-dataset F1 drops from
  0.9908 to 0.9855. The apostrophe artefact itself is gone (`don't` and the scraped
  `don t` now tokenise identically), but contraction *use* still differs (81% of cleaned
  FAKE vs 31% of cleaned REAL documents contain one), which is why `isn` and `didn`
  appear among the top FAKE terms: writing style, not markup.
- The month-grouped split (D) gives about the same score as the random split (C): with
  duplicates removed, within-month topic overlap is not what inflates the number.
- Cross-dataset, cleaning mainly changes the *threshold* behaviour: raw-text models call
  ~95-97% of LIAR statements FAKE (macro-F1 0.37-0.39); cleaned models call ~78-81% FAKE
  (macro-F1 0.45-0.50). Ranking quality (ROC-AUC 0.53-0.55) barely moves, and with a
  ROC-AUC interval of [0.4989, 0.5708] for row D the rows are not
  distinguishable from each other or from chance. (C0's higher LIAR macro-F1, 0.5004,
  is within that noise.)
- The top REAL terms after cleaning are Reuters house style: `said`, weekday names,
  `edt`/`est` timestamps, `nov`, `president donald`/`president barack`.

## 6. Leakage audit detail (month-grouped split)

Cue prevalence (title + body) and label-pure tokens, raw vs cleaned, are in
`reports/leakage_audit.md`. After cleaning, the frequent tokens that occur almost only in
one class are: `km` (0.02 FAKE), `hilarious` (0.99 FAKE), `ass` (0.98 FAKE), `cops` (0.98 FAKE), `myanmar` (0.01 FAKE), `shi` (0.02 FAKE). These are topic and style
words (Reuters uses metric `km`; Myanmar coverage is wire-only; `cops` and `hilarious`
are partisan-site register), not markup. Metadata baselines are reported for
completeness and are never model inputs: `subject` alone scores
1.0000 macro-F1, publication date alone
0.7585.

## 7. Topic clusters (context, not explanation)

K = 12 chosen by silhouette over K = 4..12 on a 5,000-article sample. Silhouette
rose steadily (K=4: 0.0518, K=5: 0.0602, K=6: 0.0667, K=7: 0.0724, K=8: 0.0764, K=9: 0.0845, K=10: 0.0886, K=11: 0.0895, K=12: 0.0923), so K sits at
the top of the searched range and the clusters are weakly separated (silhouette < 0.1);
treat them as coarse topics. Clusters, with the share of FAKE training articles:

| id | size | FAKE share | top terms |
|---|---|---|---|
| 10 | 5863 | 0.9695 | just, people, like, donald, donald trump, know, don, right |
| 5 | 2317 | 0.8364 | police, black, gun, officers, man, people, video, shooting |
| 4 | 2081 | 0.8107 | clinton, hillary, hillary clinton, campaign, sanders, democratic, presidential, bernie |
| 0 | 2125 | 0.5040 | republican, cruz, presidential, candidate, party, campaign, ted, ted cruz |
| 2 | 2345 | 0.4380 | russia, russian, intelligence, fbi, investigation, comey, putin, election |
| 9 | 1575 | 0.3505 | court, supreme court, supreme, judge, justice, ruling, case, law |
| 3 | 4146 | 0.2771 | administration, house, obama, white house, states, white, new, department |
| 8 | 1957 | 0.2325 | tax, senate, house, obamacare, healthcare, republican, republicans, legislation |
| 7 | 2454 | 0.1585 | iran, syria, saudi, al, syrian, israel, state, minister |
| 11 | 1053 | 0.1064 | korea, north korea, north, korean, nuclear, missile, china, pyongyang |
| 1 | 2765 | 0.0839 | government, killed, military, people, police, state, myanmar, security |
| 6 | 2147 | 0.0415 | eu, minister, european, party, britain, brexit, prime minister, prime |

The FAKE share varies from 0.04 to 0.97 by topic:
topic itself is correlated with the label in this dataset (Brexit and North Korea
coverage is wire news; Clinton emails and police shootings are mostly partisan sites).

## 8. Strongest terms of the production model (calibrated log-odds weight)

- Toward FAKE: gop, president trump, just, obama, watch, mr, sen, rep, hillary, america, president obama, isn, gov, didn, reportedly
- Toward REAL: said, president donald, wednesday, edt, tuesday, thursday, est, friday, president barack, nov, monday, said statement, republican, trump twitter, news conference

## 9. What was not done

- No transformer baseline; no training on several datasets. Both are the natural next
  experiment, judged by the LIAR row, not the ISOT row.
- LIAR is an imperfect cross-dataset test: one-sentence claims vs full articles, and
  labels for factual truth vs by source. It answers "does this transfer?" (no), not
  "why" in isolation.
- Grid search used `n_jobs=1` here because the sandbox blocks joblib's process pool; the
  code defaults to 4 workers.
