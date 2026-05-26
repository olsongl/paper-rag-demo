"""Synthetic eval-set generator.

Given an ingested corpus, sample chunks and ask the LLM to write a Q/A pair
grounded in each one. The chunk text is stashed as `ground_truth_context`
so we can compute upper bounds on context precision.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..ingest import get_chroma_collection
from ..llm import LLMClient, complete_json
from ..prompts import SYNTHESIS_PROMPT


def synthesize_eval_set(
    llm: LLMClient,
    n: int = 10,
    *,
    seed: int = 42,
    out_path: Path | None = None,
) -> list[dict]:
    """Sample n chunks and synthesize a Q/A pair from each.

    Returns a list of dicts with keys: question, ground_truth, source, chunk_id.
    Writes JSONL if out_path is given.
    """
    rng = random.Random(seed)
    coll = get_chroma_collection()
    data = coll.get(include=["documents", "metadatas"])
    ids = data.get("ids", [])
    docs = data.get("documents", [])
    metas = data.get("metadatas", [])
    if not ids:
        raise RuntimeError("No chunks in the store. Run ingest first.")

    pool = list(zip(ids, docs, metas, strict=False))
    sample = rng.sample(pool, k=min(n, len(pool)))

    out: list[dict] = []
    for chunk_id, doc, meta in sample:
        user = SYNTHESIS_PROMPT.replace("{source}", doc)
        try:
            pair = complete_json(
                llm,
                "You write evaluation QA pairs. Return JSON only.",
                user,
            )
        except Exception as e:
            # Skip chunks that fail synthesis rather than aborting the whole run.
            print(f"[synthesize] skipping {chunk_id}: {e}")
            continue
        out.append(
            {
                "question": pair.get("question", "").strip(),
                "ground_truth": pair.get("answer", "").strip(),
                "source": (meta or {}).get("source", "unknown"),
                "chunk_id": chunk_id,
            }
        )

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row) + "\n")

    return out
