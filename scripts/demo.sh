#!/usr/bin/env bash
# End-to-end demo: ingest -> query -> eval.
# Requires ANTHROPIC_API_KEY for the query and eval steps. Ingestion runs purely locally.

set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> Ingesting sample papers"
python -m paper_rag ingest data/sample_papers/

if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo
  echo "ANTHROPIC_API_KEY not set; skipping query and eval steps."
  echo "Set it in .env or export it, then rerun this script."
  exit 0
fi

echo
echo "==> Asking a sample question"
python -m paper_rag query "Why is scaled dot-product attention divided by sqrt(d_k)?" --show-chunks

echo
echo "==> Running the eval set"
python -m paper_rag eval --path evals/seed_questions.jsonl
