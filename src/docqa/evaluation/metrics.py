"""Pure metric functions, kept free of I/O so they are trivially unit-tested."""

from __future__ import annotations

from collections.abc import Sequence

from docqa.models import Chunk

GoldLocation = dict[str, str | int]


def matches(chunk: Chunk, gold: GoldLocation) -> bool:
    if chunk.filename != gold["file"]:
        return False
    if "page" in gold:
        return chunk.page == gold["page"]
    if "section" in gold:
        return chunk.section == gold["section"]
    return True


def first_relevant_rank(ranked: Sequence[Chunk], gold: Sequence[GoldLocation]) -> int | None:
    """1-based rank of the first chunk that matches any gold location, or None."""
    for rank, chunk in enumerate(ranked, 1):
        if any(matches(chunk, g) for g in gold):
            return rank
    return None


def hit_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def contains_all(answer: str, facts: Sequence[str]) -> bool:
    text = answer.lower()
    return all(fact.lower() in text for fact in facts)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
