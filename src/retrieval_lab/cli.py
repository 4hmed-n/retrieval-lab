"""Command line interface for retrieval-lab.

The CLI is intentionally a thin shell around the library: ``index`` builds every
retriever over a directory of documents, ``query`` runs a single query against a
saved index and ``eval`` prints a comparison table over a JSONL dataset.
"""

from __future__ import annotations

import typer

from retrieval_lab import __version__

app = typer.Typer(
    name="retrieval-lab",
    help="Implement and benchmark retrieval methods from scratch.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _root() -> None:
    """Implement and benchmark retrieval methods from scratch.

    The explicit callback keeps Typer from collapsing a single-command app into
    a bare command, which would break ``retrieval-lab version``.
    """


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover - exercised via the console script
    main()
