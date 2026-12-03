import pytest

from factlens.registry import load_artifact, resolve


def test_roundtrip_and_latest_pointer(artifact_dir, trained_model):
    model, df = trained_model
    loaded, meta = load_artifact(artifact_dir)
    assert meta["version"] == "test-v1" and meta["model_sha256"]
    assert meta["reference_stats"]["n"] == len(df)
    assert (loaded.proba_docs(df["doc"].head(5).tolist()) == model.proba_docs(df["doc"].head(5).tolist())).all()
    assert resolve(artifact_dir.parent) == artifact_dir


def test_tampered_artifact_is_refused(artifact_dir, tmp_path):
    import shutil

    copy = tmp_path / "v"
    shutil.copytree(artifact_dir, copy)
    with open(copy / "model.joblib", "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        load_artifact(copy)


def test_missing_latest_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTLENS_ARTIFACTS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="make train"):
        resolve("latest")
