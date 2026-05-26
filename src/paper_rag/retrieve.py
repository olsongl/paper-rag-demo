"""Hybrid retrieval: BM25 (sparse) + dense embeddings, fused with RRF, then reranked.

Pipeline:
  1. Dense search via Chroma   -> top_k_dense candidates
  2. BM25 over the same corpus -> top_k_bm25 candidates
  3. Reciprocal rank fusion combines the two ranked lists
  4. Cross-encoder reranker scores the fused top-N and returns top_k_rerank

Why this combo: dense models miss exact-match terms (rare names, acronyms) and BM25
misses synonyms / paraphrases. RRF is a parameter-free fusion that works well
without tuning. The reranker is the highest-quality but slowest step, so we only
run it on a small candidate set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from .config import get_settings
from .ingest import Embedder, get_chroma_collection
from .logging_utils import timed


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    chunk_index: int
    score: float  # final score (reranker if present, else fused)
    metadata: dict


def _tokenize(text: str) -> list[str]:
    """Lowercase + simple word tokenization for BM25."""
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Standard RRF: score(d) = sum over lists of 1 / (k + rank(d)).

    Returns a dict of doc_id -> fused score, higher is better. Documents missing
    from a list contribute 0 from that list.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class RerankerProtocol(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CrossEncoderReranker:
    """Lazy wrapper for the sentence-transformers cross-encoder."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = self.model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


class Retriever:
    """Stateful retriever. Keeps an in-memory BM25 index synced with Chroma.

    For a portfolio project this in-memory BM25 is fine. At larger scale you'd
    replace it with OpenSearch / Tantivy / pgroonga.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        settings = get_settings()
        self.settings = settings
        self.collection = get_chroma_collection(settings)
        self.embedder = embedder or Embedder(settings.embed_model)
        self._reranker = reranker  # optional; None disables reranking
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: dict[str, dict] = {}
        self.refresh_bm25()

    @property
    def reranker(self) -> RerankerProtocol:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.settings.rerank_model)
        return self._reranker

    def refresh_bm25(self) -> None:
        """Pull the full corpus from Chroma and rebuild the BM25 index."""
        data = self.collection.get(include=["documents", "metadatas"])
        ids = data.get("ids", [])
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        self._bm25_ids = ids
        self._bm25_docs = {
            i: {"text": d, "metadata": m or {}}
            for i, d, m in zip(ids, docs, metas, strict=False)
        }
        if not ids:
            self._bm25 = None
            return
        tokenized = [_tokenize(d) for d in docs]
        self._bm25 = BM25Okapi(tokenized)

    # ---------- per-stage retrieval ----------

    def dense_search(self, query: str, top_k: int) -> list[str]:
        if not self._bm25_ids:
            return []
        emb = self.embedder.encode([query])[0]
        res = self.collection.query(query_embeddings=[emb], n_results=top_k)
        return list(res["ids"][0]) if res.get("ids") else []

    def bm25_search(self, query: str, top_k: int) -> list[str]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(self._bm25_ids, scores, strict=False), key=lambda x: x[1], reverse=True
        )
        return [doc_id for doc_id, _ in ranked[:top_k]]

    # ---------- end-to-end ----------

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        s = self.settings
        top_k = top_k or s.top_k_rerank
        with timed("retrieve.search", query=query) as extra:
            dense_ids = self.dense_search(query, s.top_k_dense)
            bm25_ids = self.bm25_search(query, s.top_k_bm25)
            fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=s.rrf_k)
            if not fused:
                extra["candidates"] = 0
                return []
            # Take top candidates for the reranker.
            candidate_ids = [
                doc_id
                for doc_id, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)
            ][: max(s.top_k_dense, s.top_k_bm25)]

            # Rerank with cross-encoder.
            pairs = [(query, self._bm25_docs[i]["text"]) for i in candidate_ids]
            rerank_scores = self.reranker.predict(pairs)
            ranked = sorted(
                zip(candidate_ids, rerank_scores, strict=False),
                key=lambda x: x[1],
                reverse=True,
            )[:top_k]

            out: list[RetrievedChunk] = []
            for doc_id, score in ranked:
                blob = self._bm25_docs[doc_id]
                meta = blob["metadata"]
                out.append(
                    RetrievedChunk(
                        id=doc_id,
                        text=blob["text"],
                        source=meta.get("source", "unknown"),
                        chunk_index=meta.get("chunk_index", 0),
                        score=float(score),
                        metadata=meta,
                    )
                )
            extra["candidates"] = len(candidate_ids)
            extra["returned"] = len(out)
            extra["top_score"] = out[0].score if out else None
            return out
