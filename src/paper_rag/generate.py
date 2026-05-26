"""Citation-grounded generation.

Given a question:
  1. Retrieve top-k chunks via the hybrid pipeline.
  2. If the top reranker score is below `refusal_threshold`, refuse.
  3. Build a sources-numbered prompt and call the LLM.
  4. Parse out the citation numbers actually used and map them back to chunk IDs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import get_settings
from .llm import LLMClient
from .logging_utils import timed
from .prompts import GENERATION_SYSTEM, REFUSAL_TEXT, build_generation_user
from .retrieve import RetrievedChunk, Retriever


_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class AnswerCitation:
    number: int
    chunk_id: str
    source: str


@dataclass
class GenerationResult:
    question: str
    answer: str
    chunks: list[RetrievedChunk]
    citations: list[AnswerCitation]
    refused: bool
    input_tokens: int = 0
    output_tokens: int = 0


def parse_citations(text: str) -> list[int]:
    """Return the sorted, deduplicated list of citation numbers in the text."""
    out: set[int] = set()
    for match in _CITE_RE.finditer(text):
        for piece in match.group(1).split(","):
            piece = piece.strip()
            if piece.isdigit():
                out.add(int(piece))
    return sorted(out)


def answer_question(
    question: str,
    retriever: Retriever,
    llm: LLMClient,
    *,
    top_k: int | None = None,
) -> GenerationResult:
    settings = get_settings()
    top_k = top_k or settings.top_k_rerank

    with timed("generate.answer", question=question) as extra:
        chunks = retriever.search(question, top_k=top_k)

        if not chunks or chunks[0].score < settings.refusal_threshold:
            extra["refused"] = True
            extra["top_score"] = chunks[0].score if chunks else None
            return GenerationResult(
                question=question,
                answer=REFUSAL_TEXT,
                chunks=chunks,
                citations=[],
                refused=True,
            )

        contexts = [
            (i + 1, c.source, c.text) for i, c in enumerate(chunks)
        ]
        user = build_generation_user(question, contexts)
        resp = llm.complete(GENERATION_SYSTEM, user, temperature=0.0)

        cite_numbers = parse_citations(resp.text)
        citations = [
            AnswerCitation(number=n, chunk_id=chunks[n - 1].id, source=chunks[n - 1].source)
            for n in cite_numbers
            if 1 <= n <= len(chunks)
        ]

        extra["refused"] = False
        extra["citations"] = [c.number for c in citations]
        extra["chunk_ids"] = [c.id for c in chunks]
        return GenerationResult(
            question=question,
            answer=resp.text.strip(),
            chunks=chunks,
            citations=citations,
            refused=False,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
        )
