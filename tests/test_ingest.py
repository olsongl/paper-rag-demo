"""Integration: chunking + embedding (fake) + chroma round-trip."""

from __future__ import annotations

from pathlib import Path

from paper_rag.ingest import get_chroma_collection, ingest_path


def test_ingest_markdown_directory(tmp_path: Path, fake_embedder, monkeypatch) -> None:
    # Patch the Embedder constructor to return our fake.
    import paper_rag.ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "Embedder", lambda *_a, **_kw: fake_embedder)

    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.md").write_text("Alpha paragraph one.\n\nAlpha paragraph two.")
    (d / "b.md").write_text("Beta is a different topic.\n\nMore beta content here.")

    n = ingest_path(d)
    assert n >= 2

    coll = get_chroma_collection()
    data = coll.get(include=["documents", "metadatas"])
    assert len(data["ids"]) == n
    sources = {m["source"] for m in data["metadatas"]}
    assert sources == {"a.md", "b.md"}
