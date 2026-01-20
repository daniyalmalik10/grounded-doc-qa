"""Embedding providers behind one small protocol.

* ``HashingEmbedder``: offline, deterministic feature hashing of words and character trigrams. It is a
  lexical baseline, not a semantic model; it exists so tests, CI and the evaluation gate run with no
  network and no key.
* ``GeminiEmbedder``: Google's embedding API (free tier).
* ``OllamaEmbedder``: any local Ollama embedding model, e.g. ``nomic-embed-text``.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Literal, Protocol

import httpx
import numpy as np

from docqa.config import Settings
from docqa.gemini_http import post_with_retry
from docqa.retrieval.text import tokenize
from docqa.retrieval.vector import Vector, normalise

Purpose = Literal["document", "query"]


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], purpose: Purpose) -> Vector: ...


class EmbeddingError(RuntimeError):
    pass


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def embed(self, texts: list[str], purpose: Purpose = "document") -> Vector:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
            features += [f"#{t[i : i + 3]}" for t in tokens for i in range(max(len(t) - 2, 1))]
            for feature in features:
                index, sign = self._bucket(feature)
                out[row, index] += sign
        return normalise(out)


class GeminiEmbedder:
    BASE = "https://generativelanguage.googleapis.com/v1beta"
    BATCH = 100  # API limit per batchEmbedContents call

    def __init__(self, api_key: str, model: str, dim: int = 768, timeout: float = 60.0) -> None:
        self.dim = dim
        self.name = f"gemini/{model}-{dim}"
        self._model = model
        self._client = httpx.Client(timeout=timeout, headers={"x-goog-api-key": api_key})

    def embed(self, texts: list[str], purpose: Purpose = "document") -> Vector:
        task = "RETRIEVAL_DOCUMENT" if purpose == "document" else "RETRIEVAL_QUERY"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            body = {
                "requests": [
                    {
                        "model": f"models/{self._model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task,
                        "outputDimensionality": self.dim,
                    }
                    for text in texts[start : start + self.BATCH]
                ]
            }
            response = post_with_retry(self._client, f"{self.BASE}/models/{self._model}:batchEmbedContents", body)
            if response.status_code != 200:
                raise EmbeddingError(f"Gemini embeddings failed: HTTP {response.status_code} {response.text[:300]}")
            vectors.extend(item["values"] for item in response.json()["embeddings"])
        # Gemini only returns unit vectors at full size; truncated ones must be re-normalised.
        return normalise(np.asarray(vectors, dtype=np.float32))


class OllamaEmbedder:
    def __init__(self, url: str, model: str, timeout: float = 120.0) -> None:
        self.name = f"ollama/{model}"
        self._url = url.rstrip("/")
        self._model = model
        self._client = httpx.Client(timeout=timeout)
        self.dim = len(self.embed(["dimension probe"], "query")[0])

    def embed(self, texts: list[str], purpose: Purpose = "document") -> Vector:
        try:
            response = self._client.post(f"{self._url}/api/embed", json={"model": self._model, "input": texts})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Ollama embeddings failed: {exc}") from exc
        return normalise(np.asarray(response.json()["embeddings"], dtype=np.float32))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "gemini":
        if settings.gemini_api_key is None:
            raise EmbeddingError("DOCQA_EMBEDDER=gemini needs GEMINI_API_KEY")
        return GeminiEmbedder(settings.gemini_api_key.get_secret_value(), settings.gemini_embedding_model)
    if settings.embedder == "ollama":
        return OllamaEmbedder(settings.ollama_url, settings.ollama_embedding_model)
    return HashingEmbedder()
