"""Versioned model artifacts.

Layout (``artifacts/`` is gitignored; ``make train`` recreates it):

    artifacts/
      LATEST                      -> text file holding the newest version id
      <version>/
        model.joblib              FactLensModel (pipeline + calibration + topics)
        metadata.json             version, sha256 of model.joblib, library versions, config
        metrics.json              CV leaderboard, test metrics, cross-dataset metrics
        reference_stats.json      score / length / OOV distributions for drift checks
        model_card.md             human-readable card: data, metrics, limits

The SHA-256 is checked on load. joblib files are pickles: only load artifacts you built.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn

from .config import artifacts_dir
from .modeling import FactLensModel


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def new_version() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{_git_sha()}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, tuple)):
            return list(o)
        return str(o)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=_Encoder, allow_nan=True) + "\n")


def save_artifact(model: FactLensModel, metrics: dict, reference_stats: dict, card_md: str,
                  config: dict, root: Path | None = None, version: str | None = None) -> Path:
    root = Path(root or artifacts_dir())
    version = version or new_version()
    out = root / version
    out.mkdir(parents=True, exist_ok=False)
    model.meta = {**model.meta, "version": version}
    joblib.dump(model, out / "model.joblib", compress=3)
    metadata = {
        "version": version,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_sha256": _sha256(out / "model.joblib"),
        "model_name": model.model_name,
        "cleaning_version": model.cleaning_version,
        "threshold": model.threshold,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "config": config,
    }
    write_json(out / "metadata.json", metadata)
    write_json(out / "metrics.json", metrics)
    write_json(out / "reference_stats.json", reference_stats)
    (out / "model_card.md").write_text(card_md)
    (root / "LATEST").write_text(version + "\n")
    return out


def resolve(path_or_latest: str | Path | None = None) -> Path:
    if path_or_latest in (None, "", "latest"):
        root = artifacts_dir()
        latest = root / "LATEST"
        if not latest.exists():
            raise FileNotFoundError(f"No trained model in {root}. Run `make train` first.")
        return root / latest.read_text().strip()
    p = Path(path_or_latest)
    if (p / "LATEST").exists() and not (p / "model.joblib").exists():
        return p / (p / "LATEST").read_text().strip()
    return p


def load_artifact(path_or_latest: str | Path | None = None) -> tuple[FactLensModel, dict]:
    """Load model + metadata, verifying the checksum written at save time."""
    path = resolve(path_or_latest)
    metadata = json.loads((path / "metadata.json").read_text())
    digest = _sha256(path / "model.joblib")
    if digest != metadata["model_sha256"]:
        raise ValueError(f"checksum mismatch for {path / 'model.joblib'}; refusing to load")
    model = joblib.load(path / "model.joblib")
    for name in ("metrics.json", "reference_stats.json"):
        f = path / name
        metadata[name.removesuffix(".json")] = json.loads(f.read_text()) if f.exists() else {}
    metadata["model_card_md"] = (path / "model_card.md").read_text() if (path / "model_card.md").exists() else ""
    return model, metadata
