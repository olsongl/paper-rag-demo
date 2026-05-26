"""Evaluation harness: synthetic Q/A generation, LLM-as-judge metrics, runner."""

from .metrics import (
    MetricResult,
    answer_relevance,
    citation_accuracy,
    context_precision,
    faithfulness,
)
from .runner import EvalExample, EvalReport, run_eval
from .synthesize import synthesize_eval_set

__all__ = [
    "MetricResult",
    "faithfulness",
    "answer_relevance",
    "context_precision",
    "citation_accuracy",
    "EvalExample",
    "EvalReport",
    "run_eval",
    "synthesize_eval_set",
]
