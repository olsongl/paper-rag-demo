"""LLM-as-judge prompts. Each judge returns a strict JSON object.

The metrics are heavily inspired by RAGAS but simplified to one prompt per metric
and one model call. All return a 0..1 score plus a short rationale for debugging.
"""

from __future__ import annotations

FAITHFULNESS_PROMPT = """You are an evaluator. Given an ANSWER and the CONTEXT it was supposedly derived from, determine what fraction of factual claims in the ANSWER are directly supported by the CONTEXT.

Procedure:
1. Decompose the ANSWER into atomic factual claims (ignore filler words and citations).
2. For each claim, mark "supported" if the CONTEXT states or clearly implies it, else "unsupported".
3. score = supported_claims / max(total_claims, 1). Round to 2 decimals.

Return ONLY a JSON object like:
{
  "total_claims": int,
  "supported_claims": int,
  "score": float,
  "rationale": "one-sentence explanation"
}

CONTEXT:
{context}

ANSWER:
{answer}
"""


ANSWER_RELEVANCE_PROMPT = """You are an evaluator. Given a QUESTION and an ANSWER, score how directly and completely the ANSWER addresses the QUESTION on a 0..1 scale.

Rubric:
- 1.0: fully and directly answers the question
- 0.7: answers but partial or with extra noise
- 0.4: tangentially related
- 0.0: does not address the question, or is a refusal

A refusal ("I don't have enough information...") should score 0.0 ONLY if the question is answerable in principle; if the question is malformed, score 0.5.

Return ONLY a JSON object:
{
  "score": float,
  "rationale": "one-sentence explanation"
}

QUESTION:
{question}

ANSWER:
{answer}
"""


CONTEXT_PRECISION_PROMPT = """You are an evaluator. Given a QUESTION and a list of RETRIEVED chunks (numbered), decide which chunks are relevant to answering the question.

A chunk is "relevant" if it contains information that could plausibly help answer the question. Off-topic chunks are not relevant.

score = relevant_chunks / total_chunks, rounded to 2 decimals.

Return ONLY a JSON object:
{
  "relevant_ids": [int, ...],
  "total": int,
  "score": float,
  "rationale": "one-sentence explanation"
}

QUESTION:
{question}

RETRIEVED CHUNKS:
{chunks}
"""


CITATION_ACCURACY_PROMPT = """You are an evaluator. Given an ANSWER with inline citations like [1], [2] and the CITED chunks, decide for each citation whether the cited chunk actually supports the sentence(s) it is attached to.

Return ONLY a JSON object:
{
  "total_citations": int,
  "accurate_citations": int,
  "score": float,
  "rationale": "one-sentence explanation"
}

ANSWER:
{answer}

CITED CHUNKS:
{chunks}
"""


SYNTHESIS_PROMPT = """You are generating an evaluation question/answer pair for a retrieval-augmented generation system.

Given the SOURCE excerpt below, produce one question that:
- Is answerable using ONLY the source excerpt
- Is specific (not "what is this about?")
- Has a clear, factual answer

Also produce the ground-truth answer drawn directly from the excerpt.

Return ONLY a JSON object:
{
  "question": "string",
  "answer": "string"
}

SOURCE:
{source}
"""
