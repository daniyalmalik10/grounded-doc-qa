"""Settings, read from environment variables (prefix ``DOCQA_``) or a ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMChoice = Literal["auto", "gemini", "ollama", "anthropic", "extractive"]
EmbedderChoice = Literal["hashing", "gemini", "ollama"]
RerankerChoice = Literal["none", "cross-encoder", "llm"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_", env_file=".env", extra="ignore", populate_by_name=True)

    # Storage
    database_url: str = "sqlite:///data/docqa.db"
    max_upload_mb: int = 25
    # Documents to load at start-up when the store is empty (used by the public demo).
    seed_dir: Path | None = None

    # Chunking (words, not model tokens: provider-independent and cheap to compute)
    chunk_words: int = Field(default=180, ge=20)
    chunk_overlap_words: int = Field(default=40, ge=0)

    # Retrieval
    embedder: EmbedderChoice = "hashing"
    reranker: RerankerChoice = "none"
    candidates_per_retriever: int = 30
    top_k: int = 5
    rrf_k: int = 60
    # Below this BM25 + vector evidence the question is refused without an LLM call.
    min_relevance: float = 0.15

    # Generation
    llm: LLMChoice = "auto"
    llm_timeout_s: float = 60.0

    # Provider credentials and models
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    judge_model: str | None = "gemini-3.5-flash"  # a stronger model than the answerer grades faithfulness
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_embedding_model: str = "nomic-embed-text"
    anthropic_model: str = "claude-opus-5-5"
    cross_encoder_model: str = "BAAI/bge-reranker-base"

    @property
    def sqlite_path(self) -> Path | None:
        prefix = "sqlite:///"
        return Path(self.database_url.removeprefix(prefix)) if self.database_url.startswith(prefix) else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
