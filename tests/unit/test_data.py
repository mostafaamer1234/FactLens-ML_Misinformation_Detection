import pandas as pd
import pytest

from factlens.data import SchemaError, _check_not_lfs_pointer, load_liar, validate_isot_frame


def _frame(**overrides):
    base = {"title": ["a", "b", "c", "d", "e"],
            "text": ["body one", "", "body three", "body four", "x" * 60_000],
            "subject": ["News"] * 5,
            "date": ["December 31, 2017", "January 1, 2017", "https://not-a-date", "March 3, 2016 ", "May 1, 2016"]}
    base.update(overrides)
    return pd.DataFrame(base)


def test_missing_column_raises():
    with pytest.raises(SchemaError, match="missing columns"):
        validate_isot_frame(_frame().drop(columns="date"), "Fake.csv", 1)


def test_bad_label_raises():
    with pytest.raises(SchemaError):
        validate_isot_frame(_frame(), "Fake.csv", 7)


def test_bad_rows_are_quarantined_and_counted():
    out, report = validate_isot_frame(_frame(), "Fake.csv", 1)
    assert report.rows_in == 5 and report.rows_out == 2 == len(out)
    assert report.dropped == {"empty body (title only)": 1, "body longer than 50000 chars": 1, "unparseable date": 1}
    assert out["label"].eq(1).all()
    assert str(out["date"].dtype).startswith("datetime64")


def test_lfs_pointer_detected(tmp_path):
    p = tmp_path / "Fake.csv"
    p.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    with pytest.raises(SchemaError, match="git lfs pull"):
        _check_not_lfs_pointer(p)


def test_liar_binary_mapping_drops_half_true(tmp_path):
    rows = ["1\tfalse\tClaim one.\ts\tsp\tj\tst\tp\t0\t0\t0\t0\t0\tctx",
            "2\thalf-true\tClaim two.\ts\tsp\tj\tst\tp\t0\t0\t0\t0\t0\tctx",
            "3\tmostly-true\tClaim \"three\".\ts\tsp\tj\tst\tp\t0\t0\t0\t0\t0\tctx",
            "4\tpants-fire\tClaim four.\ts\tsp\tj\tst\tp\t0\t0\t0\t0\t0\tctx"]
    for split in ("train", "valid", "test"):
        (tmp_path / f"{split}.tsv").write_text("\n".join(rows) + "\n")
    df = load_liar(tmp_path)
    assert len(df) == 9  # 3 kept rows x 3 splits
    assert df.groupby("split")["label"].apply(list).to_dict()["test"] == [1, 0, 1]
    assert 'Claim "three".' in df["statement"].tolist()
