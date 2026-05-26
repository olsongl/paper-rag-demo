"""Command-line interface.

Subcommands:
  ingest      Ingest a file or directory.
  query       Ask a single question and print the answer.
  eval        Run the eval set and print a scorecard.
  synthesize  Generate a synthetic eval set from the ingested corpus.
  serve       Launch the FastAPI server.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from .config import get_settings
from .eval import run_eval, synthesize_eval_set
from .eval.runner import format_scorecard, load_examples
from .generate import answer_question
from .ingest import ingest_path
from .retrieve import Retriever


app = typer.Typer(
    add_completion=False,
    help="paper-rag: hybrid RAG with citation grounding and an LLM-as-judge eval harness.",
)
console = Console()


def _llm():
    """Construct the default LLM client lazily and surface a friendly error."""
    from .llm import get_default_client

    try:
        return get_default_client()
    except RuntimeError as e:
        console.print(f"[red]LLM unavailable:[/red] {e}")
        raise typer.Exit(code=2) from e


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="File or directory to ingest"),
) -> None:
    """Chunk, embed, and store documents under PATH."""
    if not path.exists():
        console.print(f"[red]path not found:[/red] {path}")
        raise typer.Exit(code=1)
    n = ingest_path(path)
    console.print(f"[green]Ingested {n} chunks[/green] from {path}")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to answer"),
    top_k: int = typer.Option(None, help="Override top_k_rerank"),
    show_chunks: bool = typer.Option(False, "--show-chunks", help="Print retrieved chunks"),
) -> None:
    """Ask a question against the ingested corpus."""
    retriever = Retriever()
    llm = _llm()
    result = answer_question(question, retriever, llm, top_k=top_k)

    console.print()
    console.rule("[bold]Answer[/bold]")
    console.print(Markdown(result.answer))
    if result.citations:
        console.print()
        console.rule("[bold]Citations[/bold]")
        table = Table(show_header=True)
        table.add_column("#", justify="right")
        table.add_column("Source")
        table.add_column("Chunk ID")
        for c in result.citations:
            table.add_row(str(c.number), c.source, c.chunk_id)
        console.print(table)
    if show_chunks:
        console.rule("[bold]Retrieved chunks[/bold]")
        for i, c in enumerate(result.chunks, start=1):
            console.print(f"[dim][{i}] {c.source} | score={c.score:.3f}[/dim]")
            console.print(c.text)
            console.print()


@app.command()
def eval(
    eval_path: Path = typer.Option(
        Path("evals/seed_questions.jsonl"),
        "--path",
        help="JSONL file of {question, ground_truth?} rows.",
    ),
) -> None:
    """Run the eval set and print a scorecard."""
    if not eval_path.exists():
        console.print(f"[red]eval file not found:[/red] {eval_path}")
        raise typer.Exit(code=1)
    examples = load_examples(eval_path)
    retriever = Retriever()
    llm = _llm()
    report = run_eval(examples, retriever, gen_llm=llm, judge_llm=llm)
    console.print(format_scorecard(report))
    console.print(f"\nResults saved to evals/results/latest.json")


@app.command()
def synthesize(
    n: int = typer.Option(10, help="Number of Q/A pairs to generate"),
    out: Path = typer.Option(Path("evals/synthetic.jsonl"), help="Output JSONL path"),
) -> None:
    """Generate a synthetic eval set from the ingested corpus."""
    llm = _llm()
    rows = synthesize_eval_set(llm, n=n, out_path=out)
    console.print(f"[green]Wrote {len(rows)} examples to {out}[/green]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Launch the FastAPI server."""
    import uvicorn

    uvicorn.run("paper_rag.server:app", host=host, port=port, reload=False)


@app.command()
def config() -> None:
    """Print the resolved configuration."""
    s = get_settings()
    data = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in s.model_dump().items()
        if k != "anthropic_api_key"
    }
    data["anthropic_api_key_set"] = bool(s.anthropic_api_key)
    console.print(json.dumps(data, indent=2))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
