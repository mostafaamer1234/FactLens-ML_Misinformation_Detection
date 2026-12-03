import pandas as pd

from factlens.dedup import deduplicate, exact_duplicate_keys, minhash_signatures, near_duplicate_clusters

BASE = ("The senate voted on the budget bill late on Tuesday after a long debate about spending on roads, "
        "schools and hospitals, and the measure now goes to the house where leaders expect a close vote next week. "
        "Governors from both parties have asked for more money for transit, and several mayors said the plan "
        "would leave their cities short of funds for repairs that were promised during the last campaign")


def test_exact_keys_ignore_case_and_punctuation():
    keys = exact_duplicate_keys(pd.Series(["Hello, World!", "hello world", "hello there"]))
    assert keys[0] == keys[1] != keys[2]


def test_signatures_are_deterministic():
    assert (minhash_signatures([BASE], seed=1) == minhash_signatures([BASE], seed=1)).all()


def test_near_duplicates_cluster_together_and_unrelated_do_not():
    near = BASE.replace("long debate", "lengthy debate")
    other = "Completely different article about football results and the weather in a small coastal town today"
    ids = near_duplicate_clusters([BASE, near, other], threshold=0.7)
    assert ids[0] == ids[1] != ids[2]


def test_deduplicate_counts_and_drops_label_conflicts():
    df = pd.DataFrame({
        "doc": [BASE, BASE.upper(), BASE.replace("long debate", "lengthy debate"), "conflict text here", "Conflict text here!",
                "unique article number one about farming subsidies"],
        "label": [1, 1, 1, 0, 1, 0],
    })
    out, rep = deduplicate(df, threshold=0.7)
    assert rep.exact_duplicates_removed == 1
    assert rep.near_duplicates_removed == 1
    assert rep.label_conflict_rows_removed == 2
    assert rep.rows_out == len(out) == 2
