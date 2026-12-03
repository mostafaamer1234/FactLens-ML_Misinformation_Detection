"""Paths, seeds and limits shared by every module. Override paths with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

SEED = 42

FAKE, REAL = 1, 0
LABEL_NAMES = {FAKE: "FAKE", REAL: "REAL"}


def project_root() -> Path:
    return Path(os.environ.get("FACTLENS_ROOT", Path.cwd())).resolve()


def data_dir() -> Path:
    return Path(os.environ.get("FACTLENS_DATA_DIR", project_root() / "data"))


def artifacts_dir() -> Path:
    return Path(os.environ.get("FACTLENS_ARTIFACTS_DIR", project_root() / "artifacts"))


def reports_dir() -> Path:
    return Path(os.environ.get("FACTLENS_REPORTS_DIR", project_root() / "reports"))


# Serving limits. Training documents longer than MAX_INPUT_CHARS are dropped too, so the
# service never scores text from outside the length range the model was trained on.
MAX_INPUT_CHARS = 50_000
MAX_TITLE_CHARS = 1_000
MAX_BATCH_ITEMS = 32
MAX_REQUEST_BYTES = 512_000

# Dedup: MinHash LSH settings. 16 bands x 8 rows puts the LSH S-curve midpoint near
# Jaccard 0.71; candidates are then verified against NEAR_DUP_THRESHOLD.
NEAR_DUP_THRESHOLD = 0.8
MINHASH_PERMUTATIONS = 128
LSH_BANDS = 16
SHINGLE_SIZE = 5
