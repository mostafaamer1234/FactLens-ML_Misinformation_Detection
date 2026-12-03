"""K-Means topic clusters: context for a prediction, not the reason for it.

Changes from the original (PCA on a densified matrix, K=6 picked by hand, fitted on
FAKE articles only):

* TruncatedSVD (LSA) works on the sparse TF-IDF matrix directly; PCA needed ``.toarray()``
  (~1.8 GB for this data) and centring destroys sparsity.
* Rows are L2-normalised after SVD, so Euclidean K-Means behaves like cosine
  similarity ("spherical" K-Means), which suits text.
* K is chosen by silhouette score over a range, on a fixed random sample.
* Fitted on *all* training articles, and each cluster records its share of FAKE
  articles, so the API can say "this topic was 80% FAKE in training", which is honest
  context about topic/label correlation (itself a form of shortcut).

The word contributions in ``factlens.explain`` are the explanation of the verdict; the
cluster only says what the article is about.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from .config import SEED


@dataclass
class TopicModel:
    svd: TruncatedSVD
    kmeans: KMeans
    top_terms: dict[int, list[str]]
    sizes: dict[int, int]
    fake_share: dict[int, float]
    silhouette_by_k: dict[int, float] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return int(self.kmeans.n_clusters)

    def _embed(self, x) -> np.ndarray:
        return normalize(self.svd.transform(x))

    def assign(self, x) -> np.ndarray:
        return self.kmeans.predict(self._embed(x))

    def describe(self, cluster_id: int) -> dict:
        return {
            "id": int(cluster_id),
            "top_terms": self.top_terms[int(cluster_id)],
            "train_size": self.sizes[int(cluster_id)],
            "train_fake_share": self.fake_share[int(cluster_id)],
        }

    def summary(self) -> list[dict]:
        return [self.describe(c) for c in range(self.k)]


def fit_topics(x, vocab: np.ndarray, labels: np.ndarray, k_range: range = range(4, 13),
               n_components: int = 100, sample: int = 5000, n_terms: int = 12,
               seed: int = SEED) -> TopicModel:
    n_components = min(n_components, x.shape[1] - 1, x.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    z = normalize(svd.fit_transform(x))

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(z), size=min(sample, len(z)), replace=False)
    scores: dict[int, float] = {}
    for k in k_range:
        if k >= len(sample_idx):
            break
        km = KMeans(n_clusters=k, random_state=seed, n_init=4).fit(z)
        scores[k] = float(silhouette_score(z[sample_idx], km.labels_[sample_idx]))
    best_k = max(scores, key=scores.get)
    kmeans = KMeans(n_clusters=best_k, random_state=seed, n_init=10).fit(z)

    assign = kmeans.labels_
    labels = np.asarray(labels)
    top_terms, sizes, fake_share = {}, {}, {}
    for c in range(best_k):
        members = np.where(assign == c)[0]
        sizes[c] = int(len(members))
        fake_share[c] = round(float(labels[members].mean()), 4) if len(members) else float("nan")
        mean_tfidf = np.asarray(x[members].mean(axis=0)).ravel()
        top_terms[c] = [str(vocab[i]) for i in np.argsort(mean_tfidf)[::-1][:n_terms]]
    return TopicModel(svd, kmeans, top_terms, sizes, fake_share, {k: round(v, 4) for k, v in scores.items()})
