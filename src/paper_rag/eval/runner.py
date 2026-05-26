"""End-to-end eval runner.

Reads a JSONL of {question, ground_truth?, ...} rows, runs the RAG pipeline,
computes the four metrics on each row, and writes a JSON scorecard plus a
diffable per-example results file under evals/results/.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import get_settings
from ..generate import answer_question
from ..llm import LLMClient
from ..retrieve import Retriever
from .metrics import (
    MetricResult,
    answer_relevance,
    citation_accuracy,
    context_precision,
    faithfulness,
)


@dataclass
class EvalExample:
    question: str
    ground_truth: str | None = None
    source: str | None = None
    chunk_id: str | None = None


@dataclass
class ExampleResult:
    question: str
    answer: str
    refused: bool
    retrieved_ids: list[str]
    metrics: dict[str, float]
    metric_details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalReport:
    timestamp: str
    n_examples: int
    aggregate: dict[str, float]
    examples: list[ExampleResult]
    config: dict[str, Any]


def _avg(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 3) if xs else 0.0


def load_examples(path: Path) -> list[EvalExample]:
    rows: list[EvalExample] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(
                EvalExample(
                    question=row["question"],
                    ground_truth=row.get("ground_truth"),
                    source=row.get("source"),
                    chunk_id=row.get("chunk_id"),
                )
            )
    return rows


def run_eval(
    examples: list[EvalExample],
    retriever: Retriever,
    gen_llm: LLMClient,
    judge_llm: LLMClient,
    *,
    out_dir: Path | None = None,
) -> EvalReport:
    """Run the full eval suite and return + persist the report."""
    settings = get_settings()
    out_dir = out_dir or Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_example: list[ExampleResult] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    precision_scores: list[float] = []
    citation_scores: list[float] = []

    for ex in examples:
        gen = answer_question(ex.question, retriever, gen_llm)
        contexts = [c.text for c in gen.chunks]

        if gen.refused:
            relevance = answer_relevance(
                question=ex.question, answer=gen.answer, llm=judge_llm, model=settings.judge_model
            )
            precision = context_precision(
                question=ex.question,
                contexts=contexts,
                llm=judge_llm,
                model=settings.judge_model,
            )
            metrics = {
                "faithfulness": 1.0,  # vacuously: refusal has no claims
                "answer_relevance": relevance.score,
                "context_precision": precision.score,
                "citation_accuracy": 0.0,
            }
            details: dict[str, Any] = {
                "answer_relevance": relevance.rationale,
                "context_precision": precision.rationale,
            }
        else:
            faith = faithfulness(
                answer=gen.answer, contexts=contexts, llm=judge_llm, model=settings.judge_model
            )
            relevance = answer_relevance(
                question=ex.question, answer=gen.answer, llm=judge_llm, model=settings.judge_model
            )
            precision = context_precision(
                question=ex.question,
                contexts=contexts,
                llm=judge_llm,
                model=settings.judge_model,
            )
            cited_pairs = [
                (c.number, gen.chunks[c.number - 1].text)
                for c in gen.citations
                if 1 <= c.number <= len(gen.chunks)
            ]
            cite = citation_accuracy(
                answer=gen.answer,
                cited_chunks=cited_pairs,
                llm=judge_llm,
                model=settings.judge_model,
            )
            metrics = {
                "faithfulness": faith.score,
                "answer_relevance": relevance.score,
                "context_precision": precision.score,
                "citation_accuracy": cite.score,
            }
            details = {
                "faithfulness": faith.rationale,
                "answer_relevance": relevance.rationale,
                "context_precision": precision.rationale,
                "citation_accuracy": cite.rationale,
            }

        faithfulness_scores.append(metrics["faithfulness"])
        relevance_scores.append(metrics["answer_relevance"])
        precision_scores.append(metrics["context_precision"])
        citation_scores.append(metrics["citation_accuracy"])

        per_example.append(
            ExampleResult(
                question=ex.question,
                answer=gen.answer,
                refused=gen.refused,
                retrieved_ids=[c.id for c in gen.chunks],
                metrics=metrics,
                metric_details=details,
            )
        )

    aggregate = {
        "faithfulness": _avg(faithfulness_scores),
        "answer_relevance": _avg(relevance_scores),
        "context_precision": _avg(precision_scores),
        "citation_accuracy": _avg(citation_scores),
    }
    aggregate["overall"] = round(sum(aggregate.values()) / 4, 3)

    report = EvalReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        n_examples=len(examples),
        aggregate=aggregate,
        examples=per_example,
        config={
            "gen_model": settings.gen_model,
            "judge_model": settings.judge_model,
            "embed_model": settings.embed_model,
            "rerank_model": settings.rerank_model,
            "top_k_rerank": settings.top_k_rerank,
        },
    )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"eval-{stamp}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(_report_to_dict(report), f, indent=2)
    # Also write a stable "latest" pointer for diffing in PRs.
    with (out_dir / "latest.json").open("w", encoding="utf-8") as f:
        json.dump(_report_to_dict(report), f, indent=2)
    return report


def _report_to_dict(report: EvalReport) -> dict:
    return {
        "timestamp": report.timestamp,
        "n_examples": report.n_examples,
        "aggregate": report.aggregate,
        "config": report.config,
        "examples": [asdict(ex) for ex in report.examples],
    }


def format_scorecard(report: EvalReport) -> str:
    """Pretty text scorecard for the CLI."""
    lines = [
        "",
        "=" * 56,
        f"paper-rag eval  ({report.n_examples} examples)",
        "=" * 56,
    ]
    for name in ("faithfulness", "answer_relevance", "context_precision", "citation_accuracy"):
        lines.append(f"  {name:<20} {report.aggregate[name]:.3f}")
    lines.append("-" * 56)
    lines.append(f"  {'overall':<20} {report.aggregate['overall']:.3f}")
    lines.append("=" * 56)
    return "\n".join(lines)
