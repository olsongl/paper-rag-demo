# paper-rag

A production-style retrieval-augmented generation (RAG) system for research papers, with an
LLM-as-judge evaluation harness so you can actually measure whether the answers are any good.

## What it does

`paper-rag` ingests research papers (PDF or markdown), retrieves relevant passages with a
hybrid dense + sparse pipeline and a cross-encoder reranker, and produces citation-grounded
answers with an explicit refusal path when the context is insufficient. Every answer is then
scored by an automated eval harness across four metrics: faithfulness, answer relevance,
context precision, and citation accuracy.

```
            ingest               query                                eval
            ------               -----                                ----
  papers ->  chunk  ->  embed   query  ->  BM25 ----.                each answer ->
            (sem.)    (BGE)              dense ---. \                LLM-as-judge
                       v                          v  v                  | 4 metrics
                    Chroma                       RRF + rerank            v
                                                    |                 scorecard
                                                    v                  + JSON
                                              top-k chunks
                                                    |
                                                    v
                                       LLM (citations [1], [2], ...)
                                       refuses if top score < threshold
```

## Why this matters

Most "RAG demos" wire a vector DB to an LLM and call it done. In production these systems
silently regress:

- Retrieval misses on rare terms because dense embeddings smooth over exact strings.
- Generators confidently fabricate citations or pull facts from pretraining instead of context.
- There is no automated signal to tell you any of this happened.

`paper-rag` addresses each: BM25 + dense retrieval with RRF fusion and reranking; an explicit
citation-grounded prompt with a refusal contract; and a built-in LLM-as-judge eval harness
that tracks faithfulness, relevance, precision, and citation accuracy over time.

## Architecture

```
            +-------------------+
 papers --> |  Ingest pipeline  |
            |  - chunk (sem.)   |
            |  - embed (BGE-sm) |
            |  - upsert Chroma  |
            +---------+---------+
                      |
                      v
            +-------------------+        +--------------------+
   query -->|  Hybrid retrieval |------> |  Cross-encoder     |
            |  - BM25           |        |  reranker (MiniLM) |
            |  - dense (Chroma) |        +---------+----------+
            |  - RRF fusion     |                  |
            +-------------------+                  v
                                            top-k chunks
                                                  |
                                                  v
                                        +-------------------+
                                        |  Generator (LLM)  |
                                        |  - cited answer   |
                                        |  - refusal path   |
                                        +---------+---------+
                                                  |
                                                  v
                                        +-------------------+
                                        |  Eval harness     |
                                        |  - faithfulness   |
                                        |  - answer rel.    |
                                        |  - context prec.  |
                                        |  - citation acc.  |
                                        +-------------------+
```

Retrieval pipeline in detail:

1. **Dense search** over a Chroma persistent collection, top 20.
2. **BM25 sparse search** over the same corpus (in-memory `rank_bm25` index), top 20.
3. **Reciprocal rank fusion** combines the two lists with the standard 1 / (k + rank) score (k = 60).
4. **Cross-encoder reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores the fused top candidates and returns the top 5.
5. If the top reranker score is below `refusal_threshold`, generation refuses without an LLM call.

Generation contract: the LLM is prompted with a numbered SOURCES list and must cite each claim
inline with bracketed numbers `[n]`. Citations that reference numbers outside the SOURCES list
are dropped during post-processing.

## Quickstart

### With `uv` (recommended)

```bash
git clone <this repo> paper-rag && cd paper-rag
uv sync
cp .env.example .env   # then set ANTHROPIC_API_KEY
uv run python -m paper_rag ingest data/sample_papers/
uv run python -m paper_rag query "Why is scaled dot-product attention divided by sqrt(d_k)?"
uv run python -m paper_rag eval --path evals/seed_questions.jsonl
```

### With `pip` + venv

```bash
git clone <this repo> paper-rag && cd paper-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then set ANTHROPIC_API_KEY
python -m paper_rag ingest data/sample_papers/
python -m paper_rag query "What is FlashAttention?"
python -m paper_rag eval --path evals/seed_questions.jsonl
```

### Server mode

```bash
python -m paper_rag serve
# in another shell:
curl -X POST localhost:8000/ingest -d '{"path": "data/sample_papers/"}' -H 'content-type: application/json'
curl -X POST localhost:8000/query  -d '{"question": "What is product quantization?"}' -H 'content-type: application/json'
```

### Run the test suite (no API key required)

```bash
pytest
```

All tests run against a `MockLLM` and a `FakeEmbedder`/`FakeReranker`, so the suite is
deterministic and offline.

## Eval methodology

Each example in the eval set produces one answer. The judge model (Haiku 4.5 by default; cheap
and consistent) is then asked to score the answer on four axes:

| Metric              | What it measures                                            | How it is computed                                                                |
|---------------------|-------------------------------------------------------------|-----------------------------------------------------------------------------------|
| Faithfulness        | Are the answer's factual claims supported by the context?   | Judge decomposes the answer into atomic claims and marks supported / unsupported. |
| Answer relevance    | Does the answer address the question?                       | Judge applies a 0-1 rubric; refusals to answerable questions score 0.             |
| Context precision   | Are the retrieved chunks actually relevant?                 | Judge marks each chunk relevant / irrelevant; score = relevant / total.           |
| Citation accuracy   | Do `[n]` markers point to chunks that actually support the sentence? | Judge checks each citation against its cited chunk.                       |
| Overall             | Unweighted mean of the four.                                |                                                                                   |

Scores are written to `evals/results/eval-YYYYMMDD-HHMMSS.json` and a stable
`evals/results/latest.json` pointer for diffing in PRs.

### Known limitations of LLM-as-judge

- **Verbosity bias**: judges tend to favor longer, more confident answers. We mitigate with
  short prompts that focus on factual decomposition rather than overall quality.
- **Self-preference**: a model is a more lenient judge of its own outputs. We default to
  Haiku-as-judge while generation uses Sonnet, which breaks the symmetry but is not a panacea.
- **Stochasticity**: scores have variance run-to-run even at temperature 0 because of
  tokenizer-level non-determinism. Treat single-digit-percentage swings as noise.
- **Ground-truth-free**: these metrics measure internal consistency (does the answer follow
  from the retrieved context?), not external truth. You still need a small hand-labeled set
  to anchor absolute quality.

## Sample results

Expected output on the 15-example seed set under the default config. Numbers are illustrative;
rerun `python -m paper_rag eval` to regenerate.

```
========================================================
paper-rag eval  (15 examples)
========================================================
  faithfulness         0.91
  answer_relevance     0.88
  context_precision    0.74
  citation_accuracy    0.93
--------------------------------------------------------
  overall              0.86
========================================================
```

Reading the scorecard:

- High **faithfulness** and **citation accuracy** mean the generator rarely hallucinates and
  ties claims to the right chunks.
- Moderate **context precision** is expected: retrieval over-fetches by design so the LLM
  has redundancy. Pushing this metric up means reducing `top_k_rerank` at the cost of recall.
- The seed set deliberately includes one unanswerable question to verify the refusal path.

## Tradeoffs and what I'd do next

This codebase makes opinionated choices that I would revisit at larger scale.

- **Chroma over pgvector / Qdrant**: zero-setup, single-file persistence, great for demos.
  At >10M chunks I would migrate to pgvector behind Postgres, or Qdrant for filtered search.
- **In-memory BM25**: `rank_bm25` is great until your corpus stops fitting in RAM.
  At scale, swap to OpenSearch or Tantivy (via `tantivy-py`).
- **BGE-small embeddings**: fast and surprisingly strong. For higher quality, BGE-large or
  proprietary embeddings (Voyage, OpenAI `text-embedding-3-large`) win at 5-10x cost.
- **MiniLM reranker**: fine for a portfolio project. `BAAI/bge-reranker-large` is a meaningful
  step up; Cohere Rerank or Voyage Rerank are stronger still.
- **No streaming**: the generator returns the full answer in one shot. For UX, add SSE on the
  `/query` endpoint and stream both retrieval status and tokens.
- **Single-pass retrieval**: there is no query rewriting, HyDE, or multi-hop expansion. For
  ambiguous queries those give substantial recall gains.
- **Judge model is the same family as the generator**. Better practice is to ensemble two
  judges from different model families and flag disagreement for human review.
- **No corpus versioning**: re-ingesting with new chunking parameters silently mixes old and
  new chunks. A real system needs content-addressable corpus IDs and ingestion runs.

## Tech stack

| Component       | Choice                                          | Why                                                                            |
|-----------------|-------------------------------------------------|--------------------------------------------------------------------------------|
| Language        | Python 3.11+                                    | Async + good typing; the ecosystem for embedding models is Python-first.       |
| Package manager | `uv` (with pip fallback via `pyproject.toml`)   | Fast, deterministic; `pip install -e .` still works.                           |
| Embeddings      | `sentence-transformers` + `BAAI/bge-small-en-v1.5` | Local, no API key, MTEB-strong for its size.                                |
| Reranker        | `cross-encoder/ms-marco-MiniLM-L-6-v2`          | Standard reranker, small enough to run on CPU.                                 |
| Vector store    | ChromaDB (persistent client)                    | Single-file persistence; cleanest Python API for local use.                    |
| Sparse retrieval| `rank-bm25`                                     | Pure Python, no native deps.                                                   |
| LLM             | Anthropic Claude (Sonnet 4.6 default, Haiku 4.5 judge) | Strong at structured output; cheap fast judge for evals.                 |
| API             | FastAPI + uvicorn                               | Standard, async, OpenAPI for free.                                             |
| CLI             | Typer + Rich                                    | Typed CLI with friendly output.                                                |
| Config          | pydantic-settings                               | Env-var driven config with validation.                                         |
| Testing         | pytest with a `MockLLM`                         | Suite runs offline and deterministic.                                          |

## Repository layout

```
paper-rag/
  README.md
  pyproject.toml
  .env.example
  src/paper_rag/
    __init__.py
    __main__.py
    config.py            # pydantic-settings, env-driven
    ingest.py            # chunk, embed, upsert
    retrieve.py          # hybrid + RRF + reranker
    generate.py          # citation-grounded LLM call
    eval/
      synthesize.py      # LLM generates Q/A pairs
      metrics.py         # 4 LLM-as-judge metrics
      runner.py          # orchestrates eval + writes report
    server.py            # FastAPI app
    cli.py               # typer entrypoints
    llm.py               # Anthropic client + provider abstraction
    logging_utils.py     # JSONL event log + timing
    prompts/             # generation + judge prompts
  tests/
    conftest.py          # MockLLM, fake embedder/reranker
    test_chunking.py
    test_retrieve.py
    test_citations.py
    test_metrics.py
    test_ingest.py
  data/sample_papers/    # 3 markdown excerpts
  evals/
    seed_questions.jsonl # 15 hand-curated questions
  scripts/
    demo.sh              # ingest -> query -> eval
```
