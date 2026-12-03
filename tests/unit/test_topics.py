def test_topics_choose_k_in_range_and_describe_clusters(trained_model):
    model, df = trained_model
    topics = model.topics
    assert topics.k in topics.silhouette_by_k and 2 <= topics.k <= 4
    ids = topics.assign(df["doc"].head(20).tolist())
    assert set(ids) <= set(range(topics.k))
    for c in topics.summary():
        assert 0.0 <= c["train_fake_share"] <= 1.0 and c["top_terms"]
    assert sum(c["train_size"] for c in topics.summary()) == len(df)


def test_topic_model_stays_small(trained_model):
    import pickle

    model, _ = trained_model
    assert model.topics.svd.components_.dtype.name == "float32"
    assert len(pickle.dumps(model.topics)) < 2_000_000
