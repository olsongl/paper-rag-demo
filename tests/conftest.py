"""Test fixtures.

We expose a `MockLLM` that returns canned text or canned JSON per call, plus a
deterministic `FakeEmbedder` and `FakeReranker` so retrieval tests don't need
sentence-transformers. The fixtures also redirect the chroma_dir and log_path
to per-test temp directories.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

# Make `src/` importable without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


from paper_rag.config import reset_settings_for_tests  # noqa: E402
from paper_rag.llm import LLMResponse  # noqa: E402


@dataclass
class _Call:
    system: str
    user: str
    model: str | None
    max_tokens: int | None
    temperature: float


class MockLLM:
    """Deterministic LLM stub.

    Construct with `responses=[...]` (list of strings or dicts). Each call pops
    one. If the queue empties, falls back to `default`.
    """

    def __init__(
        self,
        responses: list[str | dict] | None = None,
        default: str | dict = '{"score": 1.0, "rationale": "ok"}',
    ) -> None:
        self._responses: list[str | dict] = list(responses or [])
        self.default = default
        self.calls: list[_Call] = []

    def _next(self) -> str:
        if self._responses:
            item = self._responses.pop(0)
        else:
            item = self.default
        if isinstance(item, dict):
            return json.dumps(item)
        return item

    def complete(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(_Call(system, user, model, max_tokens, temperature))
        text = self._next()
        return LLMResponse(
            text=text,
            input_tokens=len(user) // 4,
            output_tokens=len(text) // 4,
            model=model or "mock",
        )


class FakeEmbedder:
    """Hashes tokens into a tiny fixed-dim vector so dense search is deterministic."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in _norm_tokens(t):
                v[hash(tok) % self.dim] += 1.0
            # L2 normalize
            norm = sum(x * x for x in v) ** 0.5
            if norm > 0:
                v = [x / norm for x in v]
            out.append(v)
        return out


def _norm_tokens(s: str) -> set[str]:
    return {
        t
        for t in "".join(c.lower() if c.isalnum() else " " for c in s).split()
        if t
    }


class FakeReranker:
    """Scores pairs by simple token-overlap, deterministic and bounded in [0, 1]."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        out = []
        for q, d in pairs:
            qs = _norm_tokens(q)
            ds = _norm_tokens(d)
            if not qs:
                out.append(0.0)
                continue
            out.append(len(qs & ds) / max(len(qs), 1))
        return out


@pytest.fixture(autouse=True)
def _temp_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect persistent paths into the tmp dir for every test."""
    monkeypatch.setenv("PAPER_RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("PAPER_RAG_LOG_PATH", str(tmp_path / "logs" / "events.jsonl"))
    monkeypatch.setenv("PAPER_RAG_CHUNK_SIZE", "400")
    monkeypatch.setenv("PAPER_RAG_CHUNK_OVERLAP", "80")
    monkeypatch.setenv("PAPER_RAG_TOP_K_DENSE", "5")
    monkeypatch.setenv("PAPER_RAG_TOP_K_BM25", "5")
    monkeypatch.setenv("PAPER_RAG_TOP_K_RERANK", "3")
    reset_settings_for_tests()
    yield
    reset_settings_for_tests()


@pytest.fixture()
def mock_llm() -> MockLLM:
    return MockLLM()


@pytest.fixture()
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture()
def fake_reranker() -> FakeReranker:
    return FakeReranker()
