"""Near-duplicate detection: MinHash signatures over word shingles + LSH banding (numpy).

* Shingles: every run of `k` consecutive words, hashed to 32 bits. Token hashes come from a
  vocabulary (crc32 once per distinct word), shingle hashes from a vectorised polynomial roll.
* MinHash: for each of `perms` random hash functions h(x) = (a*x + b) mod p, keep the minimum over
  the page's shingles. P[min equal] = Jaccard(A, B), so signatures estimate similarity cheaply.
* LSH: split signatures into `bands` of `rows`; pages that agree on a whole band become candidate
  pairs. With 16 bands x 4 rows the S-curve threshold is ~ (1/16)^(1/4) = 0.5, so pairs at
  0.85+ are found with near certainty. Candidates are then verified with exact Jaccard.
* Clusters: union-find over verified pairs.
"""

import zlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

PRIME = np.uint64(4_294_967_311)  # smallest prime above 2^32
MASK32 = np.uint64(0xFFFFFFFF)
U32 = npt.NDArray[np.uint32]
U64 = npt.NDArray[np.uint64]


class Vocabulary:
    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def hashes(self, words: Sequence[str]) -> U64:
        out = np.empty(len(words), dtype=np.uint64)
        for i, word in enumerate(words):
            value = self._ids.get(word)
            if value is None:
                value = zlib.crc32(word.encode())
                self._ids[word] = value
            out[i] = value
        return out


def shingle_hashes(word_hashes: U64, k: int = 5) -> U64:
    """32-bit hashes of every k-word window (fewer words than k: one shingle of all words)."""
    n = len(word_hashes)
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    k = min(k, n)
    acc = np.zeros(n - k + 1, dtype=np.uint64)
    base = np.uint64(1_000_003)
    for offset in range(k):
        acc = (acc * base + word_hashes[offset : n - k + 1 + offset]) & MASK32
    return np.unique(acc)


class MinHasher:
    def __init__(self, perms: int = 64, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.perms = perms
        self.a = rng.integers(1, 2**32 - 1, size=perms, dtype=np.uint64)
        self.b = rng.integers(0, 2**32 - 1, size=perms, dtype=np.uint64)

    def signature(self, shingles: U64) -> U32:
        if shingles.size == 0:
            return np.full(self.perms, np.iinfo(np.uint32).max, dtype=np.uint32)
        # (perms, n) matrix; a*x < 2^64 because both are < 2^32, so uint64 never overflows.
        values = (np.outer(self.a, shingles) + self.b[:, None]) % PRIME
        return values.min(axis=1).astype(np.uint32)

    def signatures(self, shingle_sets: Sequence[U64]) -> U32:
        out = np.empty((len(shingle_sets), self.perms), dtype=np.uint32)
        for i, shingles in enumerate(shingle_sets):
            out[i] = self.signature(shingles)
        return out


def lsh_candidates(signatures: U32, bands: int = 16) -> set[tuple[int, int]]:
    n, perms = signatures.shape
    rows = perms // bands
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        chunk = np.ascontiguousarray(signatures[:, band * rows : (band + 1) * rows])
        for i in range(n):
            buckets[chunk[i].tobytes()].append(i)
        for members in buckets.values():
            if 1 < len(members) <= 200:  # giant buckets mean empty/identical boilerplate
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        pairs.add((members[x], members[y]))
            elif len(members) > 200:
                first = members[0]
                pairs.update((first, other) for other in members[1:])
    return pairs


def jaccard(a: U64, b: U64) -> float:
    if a.size == 0 and b.size == 0:
        return 1.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return inter / union if union else 0.0


@dataclass(frozen=True)
class DuplicateCluster:
    members: tuple[int, ...]  # indices into the input
    max_similarity: float


def near_duplicate_clusters(
    shingle_sets: Sequence[U64],
    *,
    threshold: float = 0.85,
    hasher: MinHasher | None = None,
) -> tuple[list[DuplicateCluster], dict[int, tuple[int, float]]]:
    """Clusters of near-duplicates and, per member, its most similar partner."""
    if len(shingle_sets) < 2:
        return [], {}
    hasher = hasher or MinHasher()
    signatures = hasher.signatures(shingle_sets)
    parent = list(range(len(shingle_sets)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    best: dict[int, tuple[int, float]] = {}
    sims: dict[int, float] = defaultdict(float)
    for i, j in lsh_candidates(signatures):
        estimate = float(np.mean(signatures[i] == signatures[j]))
        if estimate < threshold - 0.15:
            continue
        similarity = jaccard(shingle_sets[i], shingle_sets[j])
        if similarity < threshold:
            continue
        parent[find(i)] = find(j)
        for a, b in ((i, j), (j, i)):
            if similarity > best.get(a, (-1, 0.0))[1]:
                best[a] = (b, similarity)
        sims[i] = max(sims[i], similarity)
        sims[j] = max(sims[j], similarity)
    groups: dict[int, list[int]] = defaultdict(list)
    for index in best:
        groups[find(index)].append(index)
    clusters = [
        DuplicateCluster(tuple(sorted(m)), round(max(sims[x] for x in m), 3))
        for m in groups.values()
        if len(m) > 1
    ]
    clusters.sort(key=lambda c: (-len(c.members), c.members[0]))
    return clusters, best
