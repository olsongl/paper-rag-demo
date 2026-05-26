"""Prompt constants for generation and LLM-as-judge evaluation.

These are kept as readable Python strings (not files) so they're easy to grep,
diff in code review, and tune. Each metric prompt is self-contained.
"""

from .generation import GENERATION_SYSTEM, REFUSAL_TEXT, build_generation_user
from .judges import (
    ANSWER_RELEVANCE_PROMPT,
    CITATION_ACCURACY_PROMPT,
    CONTEXT_PRECISION_PROMPT,
    FAITHFULNESS_PROMPT,
    SYNTHESIS_PROMPT,
)

__all__ = [
    "GENERATION_SYSTEM",
    "REFUSAL_TEXT",
    "build_generation_user",
    "FAITHFULNESS_PROMPT",
    "ANSWER_RELEVANCE_PROMPT",
    "CONTEXT_PRECISION_PROMPT",
    "CITATION_ACCURACY_PROMPT",
    "SYNTHESIS_PROMPT",
]
