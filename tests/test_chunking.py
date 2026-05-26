"""Chunking edge cases."""

from __future__ import annotations

from paper_rag.ingest import chunk_text


def test_empty_text_yields_no_chunks() -> None:
    assert chunk_text("", chunk_size=100, chunk_overlap=10, source="x.md") == []


def test_short_text_one_chunk() -> None:
    chunks = chunk_text("hello world", chunk_size=100, chunk_overlap=10, source="x.md")
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert chunks[0].source == "x.md"
    assert chunks[0].chunk_index == 0


def test_paragraph_boundaries_respected() -> None:
    text = ("alpha " * 30).strip() + "\n\n" + ("beta " * 30).strip() + "\n\n" + ("gamma " * 30).strip()
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40, source="x.md")
    assert len(chunks) >= 2
    # Each chunk should be non-empty and roughly bounded.
    for c in chunks:
        assert c.text.strip()
        assert len(c.text) <= 400  # generous bound; overlap can push slightly over


def test_oversized_paragraph_hard_splits() -> None:
    text = "x" * 1000
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20, source="x.md")
    assert len(chunks) >= 5
    for c in chunks:
        assert len(c.text) <= 200


def test_chunk_ids_are_stable() -> None:
    text = "alpha\n\nbeta\n\ngamma"
    a = chunk_text(text, chunk_size=100, chunk_overlap=10, source="x.md")
    b = chunk_text(text, chunk_size=100, chunk_overlap=10, source="x.md")
    assert [c.id for c in a] == [c.id for c in b]


def test_overlap_smaller_than_size_required() -> None:
    import pytest

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, chunk_overlap=10, source="x.md")
