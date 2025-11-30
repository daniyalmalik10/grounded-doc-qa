"""Exact cosine-similarity search over normalised embeddings held in one numpy matrix.

Brute force is exact and, at portfolio scale (≤ ~100k chunks), answers in a few milliseconds.
ADR 0002 records when to move to an ANN index such as pgvector/HNSW.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float32]


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._matrix: Vector = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: list[str], vectors: Vector) -> None:
        if vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected shape {(len(ids), self.dim)}, got {vectors.shape}")
        self.remove(set(ids) & self._pos.keys())
        self._matrix = np.vstack([self._matrix, normalise(vectors)])
        for chunk_id in ids:
            self._pos[chunk_id] = len(self._ids)
            self._ids.append(chunk_id)

    def remove(self, ids: set[str]) -> None:
        if not ids:
            return
        keep = [i for i, chunk_id in enumerate(self._ids) if chunk_id not in ids]
        self._matrix = self._matrix[keep]
        self._ids = [self._ids[i] for i in keep]
        self._pos = {chunk_id: i for i, chunk_id in enumerate(self._ids)}

    def search(self, query: Vector, limit: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        scores = self._matrix @ normalise(query.reshape(1, -1))[0]
        if allowed is not None:
            mask = np.array([chunk_id in allowed for chunk_id in self._ids])
            scores = np.where(mask, scores, -np.inf)
        limit = min(limit, len(self._ids))
        top = np.argpartition(-scores, limit - 1)[:limit]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top if np.isfinite(scores[i])]


def normalise(vectors: Vector) -> Vector:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)
