"""Generation prompts."""

from __future__ import annotations

GENERATION_SYSTEM = """You are a research assistant that answers questions strictly from provided source excerpts.

Hard rules:
1. Cite every claim with bracketed numbers like [1] or [2, 3] that map to the SOURCES list.
2. Never invent citations. Only use numbers present in the SOURCES list.
3. If the provided sources do not contain enough information to answer, reply with exactly:
   "I don't have enough information in the retrieved context to answer this."
4. Be concise. Prefer direct quotes from the sources for technical claims.
5. Do not use external knowledge beyond the provided sources.
"""

REFUSAL_TEXT = "I don't have enough information in the retrieved context to answer this."


def build_generation_user(question: str, contexts: list[tuple[int, str, str]]) -> str:
    """Render the user message.

    contexts: list of (citation_number, source_label, chunk_text).
    """
    lines = ["SOURCES:"]
    for n, source, text in contexts:
        lines.append(f"[{n}] ({source})\n{text}\n")
    lines.append(f"\nQUESTION: {question}\n")
    lines.append("Answer with inline citations [n].")
    return "\n".join(lines)
