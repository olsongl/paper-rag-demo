"""LLM-as-judge metric implementations.

Each metric is a pure function: it takes the artifacts it needs plus an LLM
client, calls a single judge prompt, and returns a MetricResult. Keeping them
independent means we can compute any subset and parallelize trivially.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..llm import LLMClient, complete_json
from ..prompts import (
    ANSWER_RELEVANCE_PROMPT,
    CITATION_ACCURACY_PROMPT,
    CONTEXT_PRECISION_PROMPT,
    FAITHFULNESS_PROMPT,
)


@dataclass
class MetricResult:
    name: str
    score: float
    rationale: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _clip(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _judge_model(settings) -> str:
    return settings.judge_model


def faithfulness(
    *, answer: str, contexts: list[str], llm: LLMClient, model: str | None = None
) -> MetricResult:
    """What fraction of the answer's claims are supported by the retrieved context?"""
    joined = "\n\n---\n\n".join(contexts)
    user = FAITHFULNESS_PROMPT.replace("{context}", joined).replace("{answer}", answer)
    data = complete_json(llm, "You are a strict evaluator. Return JSON only.", user, model=model)
    return MetricResult(
        name="faithfulness",
        score=_clip(data.get("score", 0.0)),
        rationale=str(data.get("rationale", "")),
        details={
            "total_claims": data.get("total_claims"),
            "supported_claims": data.get("supported_claims"),
        },
    )


def answer_relevance(
    *, question: str, answer: str, llm: LLMClient, model: str | None = None
) -> MetricResult:
    user = ANSWER_RELEVANCE_PROMPT.replace("{question}", question).replace(
        "{answer}", answer
    )
    data = complete_json(llm, "You are a strict evaluator. Return JSON only.", user, model=model)
    return MetricResult(
        name="answer_relevance",
        score=_clip(data.get("score", 0.0)),
        rationale=str(data.get("rationale", "")),
    )


def context_precision(
    *, question: str, contexts: list[str], llm: LLMClient, model: str | None = None
) -> MetricResult:
    chunks_str = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    user = CONTEXT_PRECISION_PROMPT.replace("{question}", question).replace(
        "{chunks}", chunks_str
    )
    data = complete_json(llm, "You are a strict evaluator. Return JSON only.", user, model=model)
    return MetricResult(
        name="context_precision",
        score=_clip(data.get("score", 0.0)),
        rationale=str(data.get("rationale", "")),
        details={"relevant_ids": data.get("relevant_ids", []), "total": data.get("total")},
    )


def citation_accuracy(
    *,
    answer: str,
    cited_chunks: list[tuple[int, str]],
    llm: LLMClient,
    model: str | None = None,
) -> MetricResult:
    """cited_chunks: list of (citation_number, chunk_text) actually cited in the answer."""
    if not cited_chunks:
        return MetricResult(
            name="citation_accuracy",
            score=0.0,
            rationale="No citations present in the answer.",
            details={"total_citations": 0, "accurate_citations": 0},
        )
    chunks_str = "\n\n".join(f"[{n}] {t}" for n, t in cited_chunks)
    user = CITATION_ACCURACY_PROMPT.replace("{answer}", answer).replace(
        "{chunks}", chunks_str
    )
    data = complete_json(llm, "You are a strict evaluator. Return JSON only.", user, model=model)
    return MetricResult(
        name="citation_accuracy",
        score=_clip(data.get("score", 0.0)),
        rationale=str(data.get("rationale", "")),
        details={
            "total_citations": data.get("total_citations"),
            "accurate_citations": data.get("accurate_citations"),
        },
    )
