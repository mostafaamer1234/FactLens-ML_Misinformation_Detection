"""Exact and near-duplicate removal, run once on the whole dataset *before* any split.

Why before: if two copies of one article land on opposite sides of a train/test split,
the test score partly measures memorisation. ISOT has 5,573 exact duplicate FAKE rows
(title + text) and many more near-copies (re-posts with a different credit line).

Exact duplicates: SHA-1 of a normalised form (lower-case, letters and digits only).

Near duplicates: MinHash + locality-sensitive hashing (LSH) over word 5-shingles.
  * Each document becomes the set of its 5-word shingles, hashed to 32-bit ints.
  * 128 random hash functions h_i(x) = (a_i * x + b_i) mod p; the signature keeps the
    minimum of each. P(min-hashes agree) equals the Jaccard similarity of the two sets.
  * The signature is cut into 16 bands of 8 rows; documents that agree on a whole band
    become candidates (S-curve midpoint ~ (1/16)^(1/8) = 0.71).
  * Candidates are verified with the signature estimate of Jaccard >= threshold (0.8)
    and merged with union-find, so each duplicate cluster keeps one member.
Clusters that contain both labels are label conflicts; the whole cluster is dropped.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import LSH_BANDS, MINHASH_PERMUTATIONS, NEAR_DUP_THRESHOLD, SEED, SHINGLE_SIZE

_MERSENNE = np.uint64((1 << 61) - 1)
_MAX32 = np.uint64(0xFFFFFFFF)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalise_for_hash(text: str) -> str:
    return _NON_ALNUM.sub(" ", str(text).lower()).strip()


def exact_duplicate_keys(texts: pd.Series) -> pd.Series:
    return texts.map(lambda t: hashlib.sha1(normalise_for_hash(t).encode()).hexdigest())


def _shingle_hashes(text: str, k: int) -> np.ndarray:
    tokens = normalise_for_hash(text).split()
    if not tokens:
        return np.array([0], dtype=np.uint64)
    token_hashes = np.fromiter((zlib.crc32(t.encode()) for t in tokens), dtype=np.uint64, count=len(tokens))
    if len(tokens) < k:
        return np.array([zlib.crc32(" ".join(tokens).encode())], dtype=np.uint64)
    # polynomial rolling combination of k consecutive token hashes, kept in 32 bits
    combined = np.zeros(len(tokens) - k + 1, dtype=np.uint64)
    for j in range(k):
        combined = (combined * np.uint64(1_000_003) + token_hashes[j : len(tokens) - k + 1 + j]) & _MAX32
    return np.unique(combined)


def minhash_signatures(texts: list[str], num_perm: int = MINHASH_PERMUTATIONS, k: int = SHINGLE_SIZE,
                       seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_MERSENNE), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(_MERSENNE), size=num_perm, dtype=np.uint64)
    sigs = np.empty((len(texts), num_perm), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i, text in enumerate(texts):
            sh = _shingle_hashes(text, k)
            # uint64 multiply wraps mod 2^64; same construction as the datasketch library
            sigs[i] = ((np.outer(sh, a) + b) % _MERSENNE & _MAX32).min(axis=0)
    return sigs


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return int(root)

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)


def near_duplicate_clusters(texts: list[str], threshold: float = NEAR_DUP_THRESHOLD,
                            bands: int = LSH_BANDS, num_perm: int = MINHASH_PERMUTATIONS,
                            seed: int = SEED) -> np.ndarray:
    """Return a cluster id per document; near-duplicates share an id (the lowest index)."""
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    sigs = minhash_signatures(texts, num_perm=num_perm, seed=seed)
    rows = num_perm // bands
    uf = _UnionFind(len(texts))
    for band in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        block = np.ascontiguousarray(sigs[:, band * rows : (band + 1) * rows])
        for i in range(len(texts)):
            buckets[block[i].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            # verify against the bucket's first member: O(bucket) instead of O(bucket^2)
            anchor = members[0]
            sims = (sigs[members[1:]] == sigs[anchor]).mean(axis=1)
            for other, sim in zip(members[1:], sims, strict=True):
                if sim >= threshold:
                    uf.union(anchor, other)
    return np.array([uf.find(i) for i in range(len(texts))])


@dataclass
class DedupReport:
    rows_in: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    label_conflict_rows_removed: int
    rows_out: int
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def deduplicate(df: pd.DataFrame, text_col: str = "doc", label_col: str = "label",
                near: bool = True, threshold: float = NEAR_DUP_THRESHOLD) -> tuple[pd.DataFrame, DedupReport]:
    """Drop exact duplicates, then near-duplicates (keep the first of each cluster)."""
    n_in = len(df)
    keys = exact_duplicate_keys(df[text_col])
    conflict_keys = set(keys[df.groupby(keys)[label_col].transform("nunique") > 1])
    is_conflict = keys.isin(conflict_keys)
    df = df[~is_conflict]
    keys = keys[~is_conflict]
    n_conflict = int(is_conflict.sum())

    exact_dup = keys.duplicated(keep="first")
    df = df[~exact_dup.values].reset_index(drop=True)
    n_exact = int(exact_dup.sum())

    n_near = 0
    if near and len(df) > 1:
        clusters = near_duplicate_clusters(df[text_col].tolist(), threshold=threshold)
        df = df.assign(dup_cluster=clusters)
        mixed = df.groupby("dup_cluster")[label_col].transform("nunique") > 1
        n_conflict += int(mixed.sum())
        df = df[~mixed]
        near_dup = df["dup_cluster"].duplicated(keep="first")
        n_near = int(near_dup.sum())
        df = df[~near_dup].drop(columns="dup_cluster").reset_index(drop=True)

    report = DedupReport(
        rows_in=n_in,
        exact_duplicates_removed=n_exact,
        near_duplicates_removed=n_near,
        label_conflict_rows_removed=n_conflict,
        rows_out=len(df),
        threshold=threshold,
    )
    return df, report
