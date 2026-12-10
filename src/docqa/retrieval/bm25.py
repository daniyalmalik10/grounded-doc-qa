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

    def search(self, query: str, limit: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        terms = set(tokenize(query))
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
