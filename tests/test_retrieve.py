"""Retrieval tests: RRF correctness + end-to-end hybrid pipeline using fakes."""

from __future__ import annotations

from paper_rag.ingest import Chunk, get_chroma_collection
from paper_rag.retrieve import Retriever, _tokenize, reciprocal_rank_fusion


def test_rrf_combines_two_lists() -> None:
    dense = ["a", "b", "c", "d"]
    bm25 = ["c", "a", "x", "y"]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    # "a" is rank 0 in dense and rank 1 in bm25, "c" is rank 2 in dense and rank 0 in bm25.
    # Both should beat purely-mid items.
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    top_two = {ranked[0][0], ranked[1][0]}
    assert top_two == {"a", "c"}


def test_rrf_empty_inputs() -> None:
    assert reciprocal_rank_fusion([]) == {}
    assert reciprocal_rank_fusion([[], []]) == {}


def test_rrf_single_list_orders_correctly() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"]], k=60)
    assert fused["a"] > fused["b"] > fused["c"]


def test_tokenize_punctuation_and_case() -> None:
    assert _tokenize("Hello, World! 42 things.") == ["hello", "world", "42", "things"]


def _seed_collection(chunks: list[Chunk], embedder) -> None:
    coll = get_chroma_collection()
    coll.upsert(
        ids=[c.id for c in chunks],
        embeddings=embedder.encode([c.text for c in chunks]),
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "source": c.source,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in chunks
        ],
    )


def test_hybrid_pipeline_returns_relevant_chunk(fake_embedder, fake_reranker) -> None:
    chunks = [
        Chunk(id="c1", text="self attention scales with sqrt of dimension", source="t.md", chunk_index=0, char_start=0, char_end=10),
        Chunk(id="c2", text="product quantization compresses embedding vectors", source="vq.md", chunk_index=0, char_start=0, char_end=10),
        Chunk(id="c3", text="reinforcement learning from human feedback aligns models", source="rl.md", chunk_index=0, char_start=0, char_end=10),
        Chunk(id="c4", text="totally unrelated cooking recipe paragraph", source="z.md", chunk_index=0, char_start=0, char_end=10),
    ]
    _seed_collection(chunks, fake_embedder)
    r = Retriever(embedder=fake_embedder, reranker=fake_reranker)
    results = r.search("self attention scales", top_k=2)
    assert results
    assert results[0].id == "c1"
    assert all(rc.id != "c4" for rc in results)


def test_empty_corpus_returns_empty(fake_embedder, fake_reranker) -> None:
    r = Retriever(embedder=fake_embedder, reranker=fake_reranker)
    assert r.search("anything") == []
