"""Reciprocal Rank Fusion: merge ranked lists without calibrating their score scales.

BM25 scores are unbounded and cosine scores live in [-1, 1], so adding them is meaningless;
RRF uses only ranks (Cormack et al., 2009).
"""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(rankings: dict[str, list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    fused: defaultdict[str, float] = defaultdict(float)
    for ranking in rankings.values():
        for rank, (item_id, _score) in enumerate(ranking, 1):
            fused[item_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)
