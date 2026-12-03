"""Load and validate the datasets.

ISOT / Kaggle "Fake and Real News" (``data/Fake.csv``, ``data/True.csv``) is the training
set. It is stored in this repo with Git LFS (``git lfs pull``); the original source is
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset (needs a Kaggle
login, so it is not downloaded by script).

LIAR (Wang, 2017: PolitiFact statements with fact-check labels) is the cross-dataset test.
It is free and public, so ``download_liar`` fetches it and checks its SHA-256.

Validation is explicit rather than silent: rows that fail a check are counted per reason
in a ``ValidationReport`` so the data card can say exactly what was dropped and why.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from .config import FAKE, MAX_INPUT_CHARS, REAL, data_dir

ISOT_COLUMNS = ("title", "text", "subject", "date")
LIAR_COLUMNS = (
    "id", "label", "statement", "subject", "speaker", "job", "state", "party",
    "barely_true_c", "false_c", "half_true_c", "mostly_true_c", "pants_fire_c", "context",
)
LIAR_URL = "https://sites.cs.ucsb.edu/~william/data/liar_dataset.zip"
LIAR_SHA256 = "611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7"
LIAR_FAKE = {"pants-fire", "false", "barely-true"}
LIAR_REAL = {"true", "mostly-true"}  # "half-true" is ambiguous and dropped

_LFS_POINTER_PREFIX = b"version https://git-lfs"


class SchemaError(ValueError):
    """The input file does not have the structure the pipeline relies on."""


@dataclass
class ValidationReport:
    source: str
    rows_in: int
    rows_out: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def drop(self, reason: str, n: int) -> None:
        if n:
            self.dropped[reason] = self.dropped.get(reason, 0) + int(n)

    def to_dict(self) -> dict:
        return asdict(self)


def _check_not_lfs_pointer(path: Path) -> None:
    with open(path, "rb") as fh:
        if fh.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX:
            raise SchemaError(
                f"{path} is a Git LFS pointer, not the data. Run `git lfs pull` (or `make data`)."
            )


def validate_isot_frame(df: pd.DataFrame, source: str, label: int) -> tuple[pd.DataFrame, ValidationReport]:
    """Check columns and types, then quarantine rows that would corrupt training.

    Rules: all four columns present; title/text are strings; the body is not empty
    (630 FAKE rows are title-only); the date parses (a few FAKE rows hold URLs or
    titles in the date column); the body is not longer than the serving limit.
    """
    missing = [c for c in ISOT_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{source}: missing columns {missing}; found {list(df.columns)}")
    if label not in (FAKE, REAL):
        raise SchemaError(f"label must be {FAKE} or {REAL}, got {label!r}")

    report = ValidationReport(source=source, rows_in=len(df))
    out = df.loc[:, list(ISOT_COLUMNS)].copy()
    for col in ISOT_COLUMNS:
        out[col] = out[col].astype("string").str.strip()

    null_text = out["text"].isna() | out["title"].isna()
    report.drop("null title or text", null_text.sum())
    out = out[~null_text]

    empty_body = out["text"].str.len() == 0
    report.drop("empty body (title only)", empty_body.sum())
    out = out[~empty_body]

    too_long = out["text"].str.len() > MAX_INPUT_CHARS
    report.drop(f"body longer than {MAX_INPUT_CHARS} chars", too_long.sum())
    out = out[~too_long]

    parsed = pd.to_datetime(out["date"], errors="coerce", format="mixed")
    bad_date = parsed.isna()
    report.drop("unparseable date", bad_date.sum())
    out = out[~bad_date].assign(date=parsed[~bad_date])

    out["label"] = label
    out["source_file"] = source
    report.rows_out = len(out)
    return out.reset_index(drop=True), report


def load_isot(directory: Path | None = None) -> tuple[pd.DataFrame, list[ValidationReport]]:
    directory = Path(directory or data_dir())
    frames, reports = [], []
    for name, label in (("Fake.csv", FAKE), ("True.csv", REAL)):
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `git lfs pull` or download the Kaggle 'Fake and Real "
                "News' dataset and place Fake.csv and True.csv in data/."
            )
        _check_not_lfs_pointer(path)
        frame, report = validate_isot_frame(pd.read_csv(path), name, label)
        frames.append(frame)
        reports.append(report)
    df = pd.concat(frames, ignore_index=True)
    df["month"] = df["date"].dt.strftime("%Y-%m")
    return df, reports


def download_liar(dest: Path | None = None, url: str = LIAR_URL, sha256: str = LIAR_SHA256) -> Path:
    """Download LIAR once, verify its checksum, and extract the three TSV files."""
    dest = Path(dest or data_dir() / "external" / "liar")
    if all((dest / f).exists() for f in ("train.tsv", "valid.tsv", "test.tsv")):
        return dest
    payload = b""
    for attempt in range(3):  # the host occasionally truncates the transfer
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (fixed https URL)
                payload = resp.read()
            break
        except (http.client.IncompleteRead, OSError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    digest = hashlib.sha256(payload).hexdigest()
    if digest != sha256:
        raise SchemaError(f"LIAR checksum mismatch: expected {sha256}, got {digest}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in ("train.tsv", "valid.tsv", "test.tsv", "README"):
            (dest / name).write_bytes(zf.read(name))
    return dest


def load_liar(directory: Path | None = None) -> pd.DataFrame:
    """LIAR as a binary task: pants-fire/false/barely-true -> FAKE, true/mostly-true -> REAL."""
    directory = Path(directory or data_dir() / "external" / "liar")
    frames = []
    for split in ("train", "valid", "test"):
        path = directory / f"{split}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `factlens download-liar` (or `make data`).")
        frame = pd.read_csv(path, sep="\t", header=None, names=list(LIAR_COLUMNS), quoting=3, dtype=str)
        if frame["statement"].isna().all():
            raise SchemaError(f"{path}: no statements parsed; is this the LIAR TSV?")
        frames.append(frame.assign(split=split))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["label"].isin(LIAR_FAKE | LIAR_REAL) & df["statement"].notna()]
    return pd.DataFrame(
        {
            "statement": df["statement"].str.strip().values,
            "label": df["label"].isin(LIAR_FAKE).astype(int).values,
            "split": df["split"].values,
        }
    )
