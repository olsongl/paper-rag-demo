"""Centralized configuration loaded from environment variables.

All knobs live here so the rest of the codebase reads from a single source of truth.
Pydantic-settings gives us validation and sensible defaults out of the box.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Override via environment variables or a .env file."""

    model_config = SettingsConfigDict(
        env_prefix="PAPER_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    gen_model: str = "claude-sonnet-4-6"
    judge_model: str = "claude-haiku-4-5-20251001"

    # Embeddings + reranker (local, no API key required)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    chroma_dir: Path = Path(".chroma")
    collection_name: str = "paper_rag"
    log_path: Path = Path("logs/events.jsonl")

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval
    top_k_dense: int = 20
    top_k_bm25: int = 20
    top_k_rerank: int = 5
    rrf_k: int = 60  # standard RRF constant from the original paper

    # Generation
    max_tokens: int = 1024
    refusal_threshold: float = 0.15  # min reranker score below which we refuse


_settings: Settings | None = None


def get_settings() -> Settings:
    """Singleton accessor so we don't reparse env on every call."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings_for_tests() -> None:
    """Allow tests to force a re-read after monkeypatching env."""
    global _settings
    _settings = None
