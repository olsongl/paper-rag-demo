"""Citation parsing + end-to-end generation with the mock LLM."""

from __future__ import annotations

from paper_rag.generate import answer_question, parse_citations
from paper_rag.ingest import Chunk, get_chroma_collection
from paper_rag.retrieve import Retriever


def test_parse_single_citation() -> None:
    assert parse_citations("This is grounded [1].") == [1]


def test_parse_multi_citation_group() -> None:
    assert parse_citations("As stated [1, 3] and again [2].") == [1, 2, 3]


def test_parse_dedupes() -> None:
    assert parse_citations("[1] and [1] and [2]") == [1, 2]


def test_parse_ignores_non_numeric() -> None:
    assert parse_citations("see [Smith] vs [3]") == [3]


def _seed(fake_embedder) -> None:
    chunks = [
        Chunk(id="a", text="Multi-head attention uses eight to sixteen heads", source="t.md", chunk_index=0, char_start=0, char_end=1),
        Chunk(id="b", text="Vector quantization reduces storage", source="vq.md", chunk_index=0, char_start=0, char_end=1),
    ]
    coll = get_chroma_collection()
    coll.upsert(
        ids=[c.id for c in chunks],
        embeddings=fake_embedder.encode([c.text for c in chunks]),
        documents=[c.text for c in chunks],
        metadatas=[
            {"source": c.source, "chunk_index": c.chunk_index, "char_start": 0, "char_end": 1}
            for c in chunks
        ],
    )


def test_answer_includes_citations(fake_embedder, fake_reranker, mock_llm) -> None:
    _seed(fake_embedder)
    retriever = Retriever(embedder=fake_embedder, reranker=fake_reranker)
    mock_llm._responses = ["Eight to sixteen heads are typical [1]."]
    result = answer_question("How many heads in multi-head attention?", retriever, mock_llm)
    assert not result.refused
    assert result.citations
    assert result.citations[0].number == 1
    assert result.citations[0].chunk_id in {"a", "b"}


def test_refusal_when_no_chunks(fake_embedder, fake_reranker, mock_llm) -> None:
    retriever = Retriever(embedder=fake_embedder, reranker=fake_reranker)
    result = answer_question("anything", retriever, mock_llm)
    assert result.refused
    assert result.answer.startswith("I don't have enough information")


def test_citations_out_of_range_are_dropped(fake_embedder, fake_reranker, mock_llm) -> None:
    _seed(fake_embedder)
    retriever = Retriever(embedder=fake_embedder, reranker=fake_reranker)
    mock_llm._responses = ["Made up citation [9] and valid [1]."]
    result = answer_question("heads?", retriever, mock_llm)
    nums = [c.number for c in result.citations]
    assert 9 not in nums
    assert 1 in nums
