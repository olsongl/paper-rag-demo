"""FastAPI server exposing the RAG pipeline over HTTP.

Endpoints:
  POST /ingest  body: {path: str}                -> {chunks_written: int}
  POST /query   body: {question: str, top_k?}    -> answer + citations + chunks
  POST /eval    body: {eval_path: str}           -> scorecard
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .eval import EvalExample, run_eval
from .eval.runner import format_scorecard, load_examples
from .generate import answer_question
from .ingest import ingest_path
from .llm import get_default_client
from .retrieve import Retriever


app = FastAPI(title="paper-rag", version="0.1.0")


class IngestRequest(BaseModel):
    path: str


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class EvalRequest(BaseModel):
    eval_path: str = "evals/seed_questions.jsonl"


# Lazily constructed singletons; instantiating sentence-transformers is slow.
_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict[str, Any]:
    path = Path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"path not found: {req.path}")
    n = ingest_path(path)
    # Force a BM25 rebuild on the live retriever.
    global _retriever
    if _retriever is not None:
        _retriever.refresh_bm25()
    return {"chunks_written": n}


@app.post("/query")
def query(req: QueryRequest) -> dict[str, Any]:
    llm = get_default_client()
    result = answer_question(req.question, get_retriever(), llm, top_k=req.top_k)
    return {
        "question": result.question,
        "answer": result.answer,
        "refused": result.refused,
        "citations": [
            {"number": c.number, "chunk_id": c.chunk_id, "source": c.source}
            for c in result.citations
        ],
        "chunks": [
            {
                "id": c.id,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "score": c.score,
                "text": c.text,
            }
            for c in result.chunks
        ],
        "usage": {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens},
    }


@app.post("/eval")
def eval_endpoint(req: EvalRequest) -> dict[str, Any]:
    path = Path(req.eval_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"eval file not found: {req.eval_path}")
    examples: list[EvalExample] = load_examples(path)
    llm = get_default_client()
    report = run_eval(examples, get_retriever(), gen_llm=llm, judge_llm=llm)
    return {
        "aggregate": report.aggregate,
        "n_examples": report.n_examples,
        "scorecard": format_scorecard(report),
    }
