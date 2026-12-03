# Model card: FactLens (see metadata.json for version)

**What it does.** Scores how much an English news article's *wording* resembles the FAKE
side of the ISOT/Kaggle "Fake and Real News" dataset (2015-2018 US politics). It does not
check facts. REAL in training means "a Reuters wire story"; FAKE means "an article from
one of the partisan sites collected by ISOT".

**Model.** `linear_svm` with `{'clf__C': 1.6, 'tfidf__ngram_range': [1, 2]}` on cleaned TF-IDF features
(cleaning v2.2), Platt-calibrated on out-of-fold training scores.
Decision threshold 0.5 on P(FAKE).

**Data.** 38268 articles after validation, publisher-cue cleaning and exact +
near-duplicate removal ({'FAKE': 17385, 'REAL': 20883}). Dedup: {'rows_in': 44255, 'exact_duplicates_removed': 5879, 'near_duplicates_removed': 106, 'label_conflict_rows_removed': 2, 'rows_out': 38268, 'threshold': 0.8}.

**Evaluation (month-grouped holdout, whole months unseen in training).**
accuracy 0.9890, precision 0.9870, recall 0.9857,
F1 0.9863 (95% CI [0.9832, 0.9892]), ROC-AUC 0.9991 (95% CI [0.9987, 0.9994]),
PR-AUC 0.9987, Brier 0.0093, ECE 0.0027.

**Cross-dataset (LIAR, PolitiFact claims).** macro-F1 0.4606, ROC-AUC 0.5358 on LIAR test (n=1016); always-FAKE macro-F1 0.3537; same pipeline trained on LIAR: 0.5968.

**Known limits.**
- In-domain scores are high because the two classes come from different outlets with
  different house styles; cue removal reduces but does not remove this (see RESULTS.md).
- Short claims, non-US or non-political news, other languages, and text after 2018 are
  out of distribution; the API warns on short inputs and high out-of-vocabulary rates.
- Probabilities are calibrated for the ISOT test distribution (about half FAKE), not for
  real-world prevalence, where FAKE is far rarer and precision would be much lower.
- Not for automated moderation decisions.

**Topic clusters** (context only): 12 clusters;
#0: republican, cruz, presidential, candidate, party (FAKE share 0.50); #1: government, killed, military, people, police (FAKE share 0.08); #2: russia, russian, intelligence, fbi, investigation (FAKE share 0.44); #3: administration, house, obama, white house, states (FAKE share 0.28); #4: clinton, hillary, hillary clinton, campaign, sanders (FAKE share 0.81); #5: police, black, gun, officers, man (FAKE share 0.84); #6: eu, minister, european, party, britain (FAKE share 0.04); #7: iran, syria, saudi, al, syrian (FAKE share 0.16); #8: tax, senate, house, obamacare, healthcare (FAKE share 0.23); #9: court, supreme court, supreme, judge, justice (FAKE share 0.35); #10: just, people, like, donald, donald trump (FAKE share 0.97); #11: korea, north korea, north, korean, nuclear (FAKE share 0.11).

**Strongest FAKE terms:** gop, president trump, just, obama, watch, mr, sen, rep, hillary, america, president obama, isn
**Strongest REAL terms:** said, president donald, wednesday, edt, tuesday, thursday, est, friday, president barack, nov, monday, said statement
