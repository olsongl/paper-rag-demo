"""Ingestion pipeline: documents -> chunks -> embeddings -> persistent store.

Design notes:
- Chunking is paragraph-then-window: we first split on blank lines, then pack
  paragraphs into ~chunk_size-character windows with overlap. This preserves
  semantic boundaries better than naive character splits while staying simple.
- Each chunk gets a stable hash-based ID so re-ingesting the same content is
  idempotent (Chroma upsert keyed by ID).
- We persist enough metadata (source path, chunk index, char span) that the
  generator can produce real citations back to the source document.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .config import Settings, get_settings
from .logging_utils import timed


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # filename or doc id
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict = field(default_factory=dict)


# ---------- chunking ----------


_PARA_SPLIT = re.compile(r"\n\s*\n+")


def _split_paragraphs(text: str) -> list[tuple[str, int]]:
    """Return list of (paragraph_text, char_offset_in_original)."""
    paras: list[tuple[str, int]] = []
    cursor = 0
    for piece in _PARA_SPLIT.split(text):
        if not piece.strip():
            cursor = text.find(piece, cursor) + len(piece)
            continue
        offset = text.find(piece, cursor)
        if offset < 0:
            offset = cursor
        paras.append((piece.strip(), offset))
        cursor = offset + len(piece)
    return paras


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    source: str = "unknown",
) -> list[Chunk]:
    """Split text into overlapping, semantic-ish chunks.

    Algorithm: pack paragraphs greedily until we exceed chunk_size, then start
    a new chunk that begins with the tail (chunk_overlap chars) of the previous.
    Single paragraphs larger than chunk_size are hard-split by character.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_start = paragraphs[0][1]
    buf_len = 0

    def flush(end_offset: int) -> None:
        nonlocal buf, buf_start, buf_len
        if not buf:
            return
        body = "\n\n".join(buf).strip()
        if not body:
            buf = []
            buf_len = 0
            return
        idx = len(chunks)
        ch = Chunk(
            id=_chunk_id(source, idx, body),
            text=body,
            source=source,
            chunk_index=idx,
            char_start=buf_start,
            char_end=end_offset,
        )
        chunks.append(ch)
        # Seed next buffer with overlap tail.
        tail = body[-chunk_overlap:] if chunk_overlap > 0 else ""
        buf = [tail] if tail else []
        buf_len = len(tail)
        buf_start = max(end_offset - len(tail), 0)

    for para, offset in paragraphs:
        # Hard split for oversized paragraphs.
        if len(para) > chunk_size:
            flush(offset)
            for i in range(0, len(para), chunk_size - chunk_overlap):
                segment = para[i : i + chunk_size]
                idx = len(chunks)
                chunks.append(
                    Chunk(
                        id=_chunk_id(source, idx, segment),
                        text=segment,
                        source=source,
                        chunk_index=idx,
                        char_start=offset + i,
                        char_end=offset + i + len(segment),
                    )
                )
            buf = []
            buf_len = 0
            buf_start = offset + len(para)
            continue

        if buf_len + len(para) + 2 > chunk_size and buf:
            flush(offset)
        if not buf:
            buf_start = offset
        buf.append(para)
        buf_len += len(para) + 2

    flush(paragraphs[-1][1] + len(paragraphs[-1][0]))
    return chunks


def _chunk_id(source: str, idx: int, body: str) -> str:
    h = hashlib.sha1(f"{source}:{idx}:{body}".encode("utf-8")).hexdigest()[:16]
    return f"{Path(source).stem}-{idx:04d}-{h}"


# ---------- document loading ----------


def load_document(path: Path) -> str:
    """Load a single document as plain text."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("pypdf is required for PDF parsing") from e
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError(f"Unsupported file type: {suffix}")


def iter_documents(root: Path) -> Iterable[tuple[str, str]]:
    """Yield (source_name, text) for every supported file under root."""
    if root.is_file():
        yield root.name, load_document(root)
        return
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in {".md", ".txt", ".pdf"}:
            yield str(p.relative_to(root)), load_document(p)


# ---------- embedding + store ----------


class Embedder:
    """Lazy wrapper around sentence-transformers so import cost is paid once."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]


def get_chroma_collection(settings: Settings | None = None):
    """Return a persistent Chroma collection. Imports lazily."""
    import chromadb

    settings = settings or get_settings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(name=settings.collection_name)


def ingest_path(path: Path, *, embedder: Embedder | None = None) -> int:
    """Ingest every supported file under `path`. Returns total chunks written."""
    settings = get_settings()
    embedder = embedder or Embedder(settings.embed_model)
    collection = get_chroma_collection(settings)

    total = 0
    with timed("ingest.run", path=str(path)) as extra:
        for source, text in iter_documents(path):
            chunks = chunk_text(
                text,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                source=source,
            )
            if not chunks:
                continue
            embeddings = embedder.encode([c.text for c in chunks])
            collection.upsert(
                ids=[c.id for c in chunks],
                embeddings=embeddings,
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
            total += len(chunks)
        extra["chunks_written"] = total
    return total
