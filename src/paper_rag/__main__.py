"""Allow `python -m paper_rag ...` to dispatch to the CLI."""

from .cli import app

if __name__ == "__main__":
    app()
