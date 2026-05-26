"""Metric tests against canned LLM-as-judge responses."""

from __future__ import annotations

from paper_rag.eval.metrics import (
    answer_relevance,
    citation_accuracy,
    context_precision,
    faithfulness,
)


def test_faithfulness_parses_score(mock_llm) -> None:
    mock_llm._responses = [
        {"total_claims": 4, "supported_claims": 3, "score": 0.75, "rationale": "ok"}
    ]
    r = faithfulness(answer="x", contexts=["y"], llm=mock_llm)
    assert r.name == "faithfulness"
    assert r.score == 0.75
    assert r.details["total_claims"] == 4


def test_answer_relevance_clipped(mock_llm) -> None:
    mock_llm._responses = [{"score": 1.5, "rationale": "out of range"}]
    r = answer_relevance(question="q", answer="a", llm=mock_llm)
    assert r.score == 1.0


def test_context_precision_zero(mock_llm) -> None:
    mock_llm._responses = [
        {"relevant_ids": [], "total": 3, "score": 0.0, "rationale": "none"}
    ]
    r = context_precision(question="q", contexts=["a", "b", "c"], llm=mock_llm)
    assert r.score == 0.0


def test_citation_accuracy_no_citations_short_circuits(mock_llm) -> None:
    r = citation_accuracy(answer="no cites", cited_chunks=[], llm=mock_llm)
    assert r.score == 0.0
    assert r.details["total_citations"] == 0
    # The mock should NOT have been called.
    assert mock_llm.calls == []


def test_citation_accuracy_with_canned(mock_llm) -> None:
    mock_llm._responses = [
        {"total_citations": 2, "accurate_citations": 2, "score": 1.0, "rationale": "ok"}
    ]
    r = citation_accuracy(
        answer="grounded [1] and grounded [2]",
        cited_chunks=[(1, "alpha"), (2, "beta")],
        llm=mock_llm,
    )
    assert r.score == 1.0


def test_metric_handles_garbage_json(mock_llm) -> None:
    # Wrap a valid object in prose - complete_json should still extract it.
    mock_llm._responses = ['Sure! Here you go: {"score": 0.42, "rationale": "ok"}']
    r = answer_relevance(question="q", answer="a", llm=mock_llm)
    assert r.score == 0.42


def test_metric_handles_code_fence(mock_llm) -> None:
    mock_llm._responses = ['```json\n{"score": 0.5, "rationale": "ok"}\n```']
    r = answer_relevance(question="q", answer="a", llm=mock_llm)
    assert r.score == 0.5
