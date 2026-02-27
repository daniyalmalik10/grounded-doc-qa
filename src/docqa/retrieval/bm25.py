"""Okapi BM25 over chunk texts, kept in memory.

Implemented here rather than imported because it is ~60 lines, has no tuning surprises, and lets
the index support incremental add/remove, which ``rank_bm25`` does not.
"""

from __future__ import annotations

import math
from collections import Counter

from docqa.retrieval.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._tf)

    def add(self, chunk_id: str, text: str) -> None:
        if chunk_id in self._tf:
            self.remove(chunk_id)
        tf = Counter(tokenize(text))
        self._tf[chunk_id] = tf
        self._len[chunk_id] = sum(tf.values())
        self._total_len += self._len[chunk_id]
        self._df.update(tf.keys())

    def remove(self, chunk_id: str) -> None:
        tf = self._tf.pop(chunk_id, None)
        if tf is None:
            return
        self._total_len -= self._len.pop(chunk_id)
        self._df.subtract(tf.keys())
        self._df += Counter()  # drop zero counts

    def correct(self, term: str) -> str:
        """Map a query term the index has never seen to the closest indexed term, so a typo such as
        'excersice' still matches 'exercise'. Short terms and terms already indexed are left alone."""
        if self._df[term] or len(term) < 4:
            return term
        max_dist = 1 if len(term) < 6 else 2 if len(term) < 9 else 3
        best: tuple[int, int, str] | None = None
        for candidate, df in self._df.items():
            if abs(len(candidate) - len(term)) > max_dist or candidate[0] != term[0]:
                continue
            dist = edit_distance(term, candidate, max_dist)
            if dist <= max_dist and (best is None or (dist, -df) < best[:2]):
                best = (dist, -df, candidate)
        return best[2] if best else term

    def search(self, query: str, limit: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        terms = {self.correct(t) for t in tokenize(query)}
        n = len(self._tf)
        if not terms or n == 0:
            return []
        avg_len = self._total_len / n
        idf = {t: math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5)) for t in terms if self._df[t]}
        scores: list[tuple[str, float]] = []
        for chunk_id, tf in self._tf.items():
            if allowed is not None and chunk_id not in allowed:
                continue
            norm = self.k1 * (1 - self.b + self.b * self._len[chunk_id] / avg_len)
            score = sum(idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in idf if tf[t])
            if score > 0:
                scores.append((chunk_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:limit]


def edit_distance(a: str, b: str, cap: int) -> int:
    """Damerau-Levenshtein distance (adjacent swaps count once), stopping early above ``cap``."""
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]
