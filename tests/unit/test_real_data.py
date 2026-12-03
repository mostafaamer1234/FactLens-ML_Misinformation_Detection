"""Checks on the real ISOT files. Skipped when they are absent or Git LFS pointers (e.g. in CI)."""

from pathlib import Path

import pytest

from factlens.config import data_dir

FAKE = data_dir() / "Fake.csv"


def _real_csv(path: Path) -> bool:
    return path.exists() and not path.read_bytes()[:30].startswith(b"version https://git-lfs")


pytestmark = [pytest.mark.data, pytest.mark.skipif(not _real_csv(FAKE), reason="ISOT CSVs not available")]


def test_schema_and_known_quarantine_counts():
    from factlens.data import load_isot

    df, reports = load_isot()
    fake = next(r for r in reports if r.source == "Fake.csv")
    assert fake.rows_in == 23481 and fake.dropped["empty body (title only)"] == 630
    assert set(df["label"]) == {0, 1}


def test_cleaned_real_data_has_no_reuters_cue():
    import pandas as pd

    from factlens.cleaning import build_documents

    true = pd.read_csv(data_dir() / "True.csv", nrows=3000)
    docs = pd.Series(build_documents(true["title"], true["text"]))
    assert true["text"].str.contains(r"\(Reuters\)").mean() > 0.95
    assert docs.str.contains("reuters", case=False).sum() == 0
    # headline survives, minus house tags like 'Factbox:' (legacy cleaner deleted ~94% of them)
    from factlens.cleaning import clean_title
    from factlens.dedup import normalise_for_hash as norm

    kept = sum(norm(d).startswith(norm(clean_title(t))[:15]) for d, t in zip(docs, true["title"], strict=True))
    assert kept / len(docs) > 0.95
