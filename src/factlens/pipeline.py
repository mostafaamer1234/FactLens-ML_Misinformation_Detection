"""End-to-end workflows: dataset preparation, the leakage audit, production training,
and the before/after ablation. Each writes JSON + Markdown into ``reports/``.
"""

from __future__ import annotations

import logging
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import CLEANING_VERSION, build_documents, clean_text, raw_document
from .config import SEED, data_dir, reports_dir
from .data import load_isot, load_liar
from .dedup import deduplicate
from .explain import top_features
from .leakage import audit
from .metrics import bootstrap_ci, classification_metrics, reliability_table
from .modeling import (
    FactLensModel,
    _sigmoid,
    build_selected,
    fit_platt,
    out_of_fold_scores,
    raw_score,
    select_model,
)
from .monitoring import reference_stats, text_stats
from .registry import save_artifact, write_json
from .splits import assert_disjoint_groups, cv_folds, holdout
from .topics import fit_topics

log = logging.getLogger("factlens")

DEFAULT_MODEL = ("logreg", {"tfidf__ngram_range": (1, 2), "clf__C": 4.0})


# --------------------------------------------------------------------------- data

# Frozen copy of the Nov-2026 cleaner (text_cleaning.strip_artifacts, still used by the
# Flask/Vercel demo) so the ablation can reproduce its numbers from inside the package.
_LEGACY = re.compile(
    "|".join(f"(?:{p})" for p in [
        r"^.{0,120}?\(reuters\)\s*-\s*", r"\breuters\b", r"featured image (via|by|credit)[^.\n]*",
        r"photo by [^.\n]*", r"image (via|credit)[^.\n]*", r"21st century wire", r"pic\.twitter\.com/\S+",
        r"https?://\S+", r"@\w+", r"getty images", r"\bvia\s+(youtube|twitter|facebook)\b",
    ]),
    re.IGNORECASE | re.MULTILINE,
)


def legacy_clean(text: str) -> str:
    return re.sub(r"\s+", " ", _LEGACY.sub(" ", str(text))).strip()


def legacy_documents(df: pd.DataFrame) -> list[str]:
    """Legacy cleaning ran over title + body together, which is what deleted REAL headlines."""
    return [legacy_clean(f"{t} {b}") for t, b in zip(df["title"], df["text"], strict=True)]


def prepare_dataset(directory: Path | None = None, clean: str | bool = True, dedup: bool = True,
                    sample: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Validate -> build documents (cleaned or raw) -> deduplicate. No split yet."""
    df, reports = load_isot(directory)
    if sample:
        parts = [g.sample(min(len(g), sample // 2), random_state=SEED) for _, g in df.groupby("label")]
        df = pd.concat(parts).sort_index().reset_index(drop=True)
    df["raw"] = [raw_document(t, b) for t, b in zip(df["title"], df["text"], strict=True)]
    if clean == "legacy":
        df["doc"] = legacy_documents(df)
    elif clean:
        df["doc"] = build_documents(df["title"], df["text"])
    else:
        df["doc"] = df["raw"]
    empty = df["doc"].str.split().str.len().fillna(0) < 5
    df = df[~empty].reset_index(drop=True)
    info = {
        "validation": [r.to_dict() for r in reports],
        "dropped_short_after_cleaning": int(empty.sum()),
        "cleaning": "legacy" if clean == "legacy" else (CLEANING_VERSION if clean else "none"),
    }
    if dedup:
        df, rep = deduplicate(df, text_col="doc")
        info["dedup"] = rep.to_dict()
    info["rows"] = len(df)
    info["label_counts"] = {"FAKE": int((df["label"] == 1).sum()), "REAL": int((df["label"] == 0).sum())}
    return df, info


def liar_documents(liar: pd.DataFrame, clean: str | bool) -> list[str]:
    if clean == "legacy":
        return [legacy_clean(s) for s in liar["statement"]]
    if clean:
        return [clean_text(s) for s in liar["statement"]]
    return liar["statement"].tolist()


# --------------------------------------------------------------------------- model

def fit_calibrated(name: str, params: dict, docs: list[str], y: np.ndarray, folds) -> FactLensModel:
    """Fit the selected pipeline on all training docs; Platt-calibrate on out-of-fold scores."""
    pipe = build_selected(name, params)
    a, b = fit_platt(out_of_fold_scores(pipe, docs, y, folds), y)
    pipe.fit(np.asarray(docs, dtype=object), y)
    return FactLensModel(pipeline=pipe, platt_a=a, platt_b=b, model_name=name,
                         meta={"params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}})


def evaluate_liar(model: FactLensModel, name: str, params: dict, clean: str | bool,
                  liar_dir: Path | None = None) -> dict | None:
    """Cross-dataset test on LIAR, plus trivial and in-domain reference baselines."""
    try:
        liar = load_liar(liar_dir)
    except FileNotFoundError as exc:
        log.warning("LIAR not available, skipping cross-dataset evaluation: %s", exc)
        return None
    docs = liar_documents(liar, clean)
    y = liar["label"].to_numpy()
    test_mask = (liar["split"] == "test").to_numpy()
    probs = model.proba_docs(docs)
    out = {
        "n_all": int(len(liar)),
        "n_test": int(test_mask.sum()),
        "label_mapping": "FAKE = pants-fire, false, barely-true; REAL = true, mostly-true; half-true dropped",
        "isot_model_on_all_liar": classification_metrics(y, probs),
        "isot_model_on_liar_test": classification_metrics(y[test_mask], probs[test_mask]),
        "isot_model_on_liar_test_bootstrap_95ci": bootstrap_ci(y[test_mask], probs[test_mask]),
        "always_fake_on_liar_test": classification_metrics(y[test_mask], np.ones(test_mask.sum())),
        "predicted_fake_rate_all": round(float((probs >= model.threshold).mean()), 4),
    }
    # in-domain ceiling for this model family: same pipeline trained on LIAR train, tested on LIAR test
    train_mask = (liar["split"] == "train").to_numpy()
    docs_arr = np.asarray(docs, dtype=object)
    ref = build_selected(name, params).fit(docs_arr[train_mask], y[train_mask])
    out["liar_trained_same_pipeline_on_liar_test"] = classification_metrics(
        y[test_mask], _sigmoid(raw_score(ref, docs_arr[test_mask]))
    )
    return out


# --------------------------------------------------------------------------- reports

def _fmt(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def metrics_table(rows: dict[str, dict], cols=("accuracy", "precision", "recall", "f1", "macro_f1",
                                                 "roc_auc", "pr_auc", "brier")) -> str:
    head = "| Setup | n | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols) + "\n"
    body = "".join(
        f"| {name} | {m['n']} | " + " | ".join(_fmt(m.get(c)) for c in cols) + " |\n" for name, m in rows.items()
    )
    return head + body


def run_audit(directory: Path | None = None, out_dir: Path | None = None, sample: int | None = None) -> dict:
    """Cue-only baselines on raw vs cleaned text, on the same month-grouped split."""
    out_dir = Path(out_dir or reports_dir())
    df, info = prepare_dataset(directory, clean=True, dedup=True, sample=sample)
    tr, te = holdout(df, "grouped")
    train, test = df.iloc[tr], df.iloc[te]
    result = {
        "dataset": info,
        "split": "month-grouped holdout",
        "raw_text": audit(train, test, "raw"),
        "cleaned_text": audit(train, test, "doc"),
    }
    write_json(out_dir / "leakage_audit.json", result)
    md = ["# Leakage audit (generated by `factlens audit`)\n",
          f"Rows after validation, cleaning and dedup: {info['rows']}; test rows: {len(test)} (month-grouped).\n",
          "## Cue-only baselines on RAW text\n", metrics_table(result["raw_text"]["baselines"]),
          "\n## Cue-only baselines on CLEANED text\n", metrics_table(result["cleaned_text"]["baselines"]),
          "\n## Cue prevalence (share of documents containing the cue)\n",
          "| Cue | FAKE raw | REAL raw | FAKE cleaned | REAL cleaned |\n|---|---|---|---|---|\n"]
    for cue, v in result["raw_text"]["cue_prevalence"].items():
        c = result["cleaned_text"]["cue_prevalence"][cue]
        md.append(f"| {cue} | {v['FAKE']:.4f} | {v['REAL']:.4f} | {c['FAKE']:.4f} | {c['REAL']:.4f} |\n")
    for key, title in (("raw_text", "RAW"), ("cleaned_text", "CLEANED")):
        toks = ", ".join(f"{t['token']} ({t['share_fake']:.2f})" for t in result[key]["label_pure_tokens"][:20])
        md.append(f"\n**Label-pure frequent tokens, {title}** (token (share FAKE), in >=1% of docs, >=98% one class): {toks}\n")
    (out_dir / "leakage_audit.md").write_text("".join(md))
    return result


def render_model_card(version_hint: str, info: dict, sel: dict, test: dict, ci: dict, liar: dict | None,
                      topics: list[dict], top: dict) -> str:
    liar_line = "not run (LIAR not downloaded)"
    if liar:
        m = liar["isot_model_on_liar_test"]
        liar_line = (f"macro-F1 {m['macro_f1']:.4f}, ROC-AUC {m['roc_auc']:.4f} on LIAR test (n={m['n']}); "
                     f"always-FAKE macro-F1 {liar['always_fake_on_liar_test']['macro_f1']:.4f}; same pipeline "
                     f"trained on LIAR: {liar['liar_trained_same_pipeline_on_liar_test']['macro_f1']:.4f}")
    return f"""# Model card: FactLens {version_hint}

**What it does.** Scores how much an English news article's *wording* resembles the FAKE
side of the ISOT/Kaggle "Fake and Real News" dataset (2015-2018 US politics). It does not
check facts. REAL in training means "a Reuters wire story"; FAKE means "an article from
one of the partisan sites collected by ISOT".

**Model.** `{sel['best_name']}` with `{sel['best_params']}` on cleaned TF-IDF features
(cleaning v{CLEANING_VERSION}), Platt-calibrated on out-of-fold training scores.
Decision threshold 0.5 on P(FAKE).

**Data.** {info['rows']} articles after validation, publisher-cue cleaning and exact +
near-duplicate removal ({info['label_counts']}). Dedup: {info.get('dedup')}.

**Evaluation (month-grouped holdout, whole months unseen in training).**
accuracy {test['accuracy']:.4f}, precision {test['precision']:.4f}, recall {test['recall']:.4f},
F1 {test['f1']:.4f} (95% CI {ci['f1']}), ROC-AUC {test['roc_auc']:.4f} (95% CI {ci['roc_auc']}),
PR-AUC {test['pr_auc']:.4f}, Brier {test['brier']:.4f}, ECE {test['ece']:.4f}.

**Cross-dataset (LIAR, PolitiFact claims).** {liar_line}.

**Known limits.**
- In-domain scores are high because the two classes come from different outlets with
  different house styles; cue removal reduces but does not remove this (see RESULTS.md).
- Short claims, non-US or non-political news, other languages, and text after 2018 are
  out of distribution; the API warns on short inputs and high out-of-vocabulary rates.
- Probabilities are calibrated for the ISOT test distribution (about half FAKE), not for
  real-world prevalence, where FAKE is far rarer and precision would be much lower.
- Not for automated moderation decisions.

**Topic clusters** (context only): {len(topics)} clusters;
{'; '.join(f"#{t['id']}: {', '.join(t['top_terms'][:5])} (FAKE share {t['train_fake_share']:.2f})" for t in topics)}.

**Strongest FAKE terms:** {', '.join(t['term'] for t in top['fake'][:12])}
**Strongest REAL terms:** {', '.join(t['term'] for t in top['real'][:12])}
"""


@dataclass
class TrainConfig:
    data_dir: Path | None = None
    liar_dir: Path | None = None
    sample: int | None = None
    n_splits: int = 5
    n_jobs: int = 4
    artifacts_root: Path | None = None
    reports: Path | None = None
    skip_search: bool = False


def train_production(cfg: TrainConfig) -> Path:
    t0 = time.time()
    df, info = prepare_dataset(cfg.data_dir, clean=True, dedup=True, sample=cfg.sample)
    log.info("dataset ready: %s rows (%.0fs)", len(df), time.time() - t0)
    tr, te = holdout(df, "grouped")
    train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    assert_disjoint_groups(train, test)
    folds = cv_folds(train, "grouped", n_splits=cfg.n_splits)
    docs, y = train["doc"].tolist(), train["label"].to_numpy()

    if cfg.skip_search:
        name, params = DEFAULT_MODEL
        sel_dict = {"best_name": name, "best_params": params, "leaderboard": [], "note": "search skipped"}
    else:
        with tempfile.TemporaryDirectory(prefix="factlens-cache-") as cache:
            sel = select_model(docs, y, folds, cache_dir=Path(cache), n_jobs=cfg.n_jobs)
        name, params = sel.best_name, sel.best_params
        sel_dict = sel.to_dict()
        log.info("selected %s %s in %.0fs", name, params, sel.seconds)

    model = fit_calibrated(name, params, docs, y, folds)
    p_test = model.proba_docs(test["doc"].tolist())
    y_test = test["label"].to_numpy()
    test_metrics = classification_metrics(y_test, p_test)
    uncal = _sigmoid(model.score_docs(test["doc"].tolist()))
    test_metrics_uncal = classification_metrics(y_test, uncal)
    ci = bootstrap_ci(y_test, p_test)

    tfidf = model.pipeline[0]
    topics = fit_topics(train["doc"].tolist(), y)
    model.topics = topics

    liar = evaluate_liar(model, name, params, clean=True, liar_dir=cfg.liar_dir)
    top = top_features(model, k=25)
    ref = reference_stats(p_test, [text_stats(tfidf, d) for d in test["doc"]])

    metrics = {
        "dataset": info,
        "split": {"kind": "month-grouped holdout", "train_rows": len(train), "test_rows": len(test),
                  "test_months": sorted(test["month"].unique().tolist()), "cv": f"{cfg.n_splits}-fold StratifiedGroupKFold by month"},
        "selection": sel_dict,
        "calibration": {"method": "platt on out-of-fold scores", "a": model.platt_a, "b": model.platt_b},
        "test": test_metrics,
        "test_uncalibrated_sigmoid_of_score": test_metrics_uncal,
        "test_bootstrap_95ci": ci,
        "test_reliability": {"calibrated": reliability_table(y_test, p_test),
                             "uncalibrated_sigmoid_of_score": reliability_table(y_test, uncal)},
        "cross_dataset_liar": liar,
        "topics": {"k": topics.k, "silhouette_by_k": topics.silhouette_by_k, "clusters": topics.summary()},
        "top_features": top,
        "seconds": round(time.time() - t0, 1),
    }
    card = render_model_card("(see metadata.json for version)", info, sel_dict, test_metrics, ci, liar,
                             topics.summary(), top)
    config = {"sample": cfg.sample, "n_splits": cfg.n_splits, "seed": SEED, "split": "grouped",
              "data_dir": str(cfg.data_dir or data_dir())}
    path = save_artifact(model, metrics, ref, card, config, root=cfg.artifacts_root)
    rdir = Path(cfg.reports or reports_dir())
    write_json(rdir / "train_metrics.json", {**metrics, "artifact_version": path.name})
    (rdir / "model_card.md").write_text(card)
    log.info("saved %s (%.0fs total)", path, time.time() - t0)
    return path


# --------------------------------------------------------------------------- ablation

CONDITIONS = [
    ("A. original: raw text, no dedup, random split", False, False, "stratified"),
    ("B. + exact & near-duplicate removal", False, True, "stratified"),
    ("C0. + legacy Nov-2026 cleaner (strip_artifacts)", "legacy", True, "stratified"),
    ("C. + cleaning v2 (this upgrade)", True, True, "stratified"),
    ("D. + month-grouped split (headline)", True, True, "grouped"),
]


def run_experiments(directory: Path | None = None, liar_dir: Path | None = None, out_dir: Path | None = None,
                    model: tuple[str, dict] = DEFAULT_MODEL, sample: int | None = None, n_splits: int = 3) -> dict:
    """Same model config under each condition; reports test metrics, cue baselines and LIAR."""
    name, params = model
    out_dir = Path(out_dir or reports_dir())
    cache: dict = {}
    results: dict = {"model": {"name": name, "params": params}, "conditions": {}}
    for label, clean, dedup, split in CONDITIONS:
        t0 = time.time()
        key = (clean, dedup)
        if key not in cache:
            cache[key] = prepare_dataset(directory, clean=clean, dedup=dedup, sample=sample)
        df, info = cache[key]
        tr, te = holdout(df, split)
        train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        folds = cv_folds(train, split, n_splits=n_splits)
        fitted = fit_calibrated(name, params, train["doc"].tolist(), train["label"].to_numpy(), folds)
        p = fitted.proba_docs(test["doc"].tolist())
        aud = audit(train, test, "doc")
        liar = evaluate_liar(fitted, name, params, clean=clean, liar_dir=liar_dir)
        results["conditions"][label] = {
            "rows": info["rows"], "dedup": info.get("dedup"), "train_rows": len(train), "test_rows": len(test),
            "test": classification_metrics(test["label"].to_numpy(), p),
            "test_bootstrap_95ci": bootstrap_ci(test["label"].to_numpy(), p, n_boot=300),
            "cue_baselines": aud["baselines"],
            "liar": liar,
            "top_real_terms": [t["term"] for t in top_features(fitted, 10)["real"]],
            "top_fake_terms": [t["term"] for t in top_features(fitted, 10)["fake"]],
            "seconds": round(time.time() - t0, 1),
        }
        log.info("%s done in %.0fs", label, time.time() - t0)
    write_json(out_dir / "experiments.json", results)
    (out_dir / "experiments.md").write_text(render_experiments_md(results))
    return results


def render_experiments_md(results: dict) -> str:
    conds = results["conditions"]
    md = [f"# Before/after ablation (generated by `factlens experiments`)\n\nModel: `{results['model']}`, "
          "Platt-calibrated on out-of-fold training scores. Positive class = FAKE.\n\n## In-dataset test metrics\n\n",
          metrics_table({k: v["test"] for k, v in conds.items()}),
          "\n## Cue-only baselines on the same test split (macro-F1 / ROC-AUC)\n\n",
          "| Setup | no-(Reuters) rule | no-bare-CAPS-dateline rule (control) | cue-only LR | subject only | date only |\n|---|---|---|---|---|---|\n"]
    for k, v in conds.items():
        b = list(v["cue_baselines"].values())
        md.append(f"| {k} | " + " | ".join(f"{_fmt(m['macro_f1'])} / {_fmt(m['roc_auc'])}" for m in b) + " |\n")
    md.append("\n## Cross-dataset: LIAR test split (PolitiFact claims)\n\n"
              "| Setup | macro-F1 | ROC-AUC | F1 (FAKE) | predicted FAKE rate (all LIAR) |\n|---|---|---|---|---|\n")
    for k, v in conds.items():
        if v["liar"]:
            m = v["liar"]["isot_model_on_liar_test"]
            md.append(f"| {k} | {_fmt(m['macro_f1'])} | {_fmt(m['roc_auc'])} | {_fmt(m['f1'])} | "
                      f"{v['liar']['predicted_fake_rate_all']:.4f} |\n")
    any_liar = next((v["liar"] for v in conds.values() if v["liar"]), None)
    if any_liar:
        af, ref = any_liar["always_fake_on_liar_test"], any_liar["liar_trained_same_pipeline_on_liar_test"]
        md.append(f"\nReference on LIAR test: always-FAKE macro-F1 {_fmt(af['macro_f1'])}; same pipeline trained "
                  f"on LIAR train: macro-F1 {_fmt(ref['macro_f1'])}, ROC-AUC {_fmt(ref['roc_auc'])}.\n")
    md.append("\n## Strongest REAL-side terms per setup\n\n")
    for k, v in conds.items():
        md.append(f"- {k}: {', '.join(v['top_real_terms'])}\n")
    return "".join(md)
