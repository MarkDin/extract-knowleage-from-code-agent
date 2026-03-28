"""CLI entry point — all dk commands via Typer.

Commands: scan, search, digest, today, status, eval, init
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import typer

from .config import Config, validate_api_key, load_config
from .digest import generate_digest
from .eval import run_eval
from .extractor import Extractor
from .scanner import _parse_since, process_files_batch, scan_sources
from .shell import init_notify, init_shell, uninstall_shell
from .storage import (
    Storage,
    get_knowledge_by_date,
    get_knowledge_since,
    get_status,
    init_db,
    search_knowledge,
)

app = typer.Typer(help="DevKnowledge — extract knowledge from AI coding conversations")
eval_app = typer.Typer(help="Prompt evaluation commands")
app.add_typer(eval_app, name="eval")

logger = logging.getLogger("devknowledge")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
    )


def _load_config() -> Config:
    return load_config()


def _get_extractor(config: Config) -> Extractor:
    validate_api_key(config)
    return Extractor(
        client_entries=config.llm.resolved_clients,
        temperature=config.llm.temperature,
        max_retries=config.llm.max_retries,
    )


@app.command()
def scan(
    since: str | None = typer.Option(None, "--since", help="Time filter: 7d, 2w, or YYYY-MM-DD"),
    retry: bool = typer.Option(False, "--retry", help="Retry previously failed files only"),
    workers: int = typer.Option(4, "--workers", "-w", help="Max concurrent workers"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Scan AI coding conversations and extract knowledge."""
    _setup_logging(verbose)
    config = _load_config()
    extractor = _get_extractor(config)

    storage = Storage()

    if retry:
        failed_convs = storage.get_failed_conversations()
        files = [c["file_path"] for c in failed_convs]
        if not files:
            typer.echo("No failed conversations to retry.")
            raise typer.Exit()
    else:
        files = scan_sources(config, since=since)
    if not files:
        typer.echo("No conversation files found.")
        raise typer.Exit()

    typer.echo(f"Found {len(files)} conversation(s).")

    total = len(files)
    counters = {"success": 0, "unchanged": 0, "skipped": 0, "failed": 0, "done": 0}

    def _on_complete(idx: int, fpath: str, result: dict) -> None:
        counters["done"] += 1
        n = counters["done"]
        status = result["status"]
        items = result.get("items", 0)
        name = Path(fpath).name

        if status == "success":
            counters["success"] += 1
            typer.echo(f"  [{n}/{total}] {name} OK ({items} items)")
        elif status == "unchanged":
            counters["unchanged"] += 1
            typer.echo(f"  [{n}/{total}] {name} unchanged")
        elif status == "skipped":
            counters["skipped"] += 1
            typer.echo(f"  [{n}/{total}] {name} skipped ({result.get('error', '')})")
        elif status == "failed":
            counters["failed"] += 1
            typer.echo(f"  [{n}/{total}] {name} FAILED ({result.get('error', '')})")

    process_files_batch(files, config, extractor, storage, force=retry, max_workers=workers, on_complete=_on_complete)

    typer.echo(f"\nDone: {counters['success']} processed, {counters['unchanged']} unchanged, {counters['skipped']} skipped, {counters['failed']} failed.")

    storage.close()


@app.command()
def search(
    query: str = typer.Argument(help="Search query"),
    limit: int = typer.Option(20, "--limit", "-n", help="Max results"),
    type_filter: str | None = typer.Option(None, "--type", help="Filter by type"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Search extracted knowledge."""
    _setup_logging(verbose)
    conn = init_db()

    results = search_knowledge(conn, query, limit=limit, type_filter=type_filter)

    if not results:
        typer.echo("No results found.")
        conn.close()
        raise typer.Exit()

    for row in results:
        item_type = row.get("type", "")
        content = row.get("content", "")
        context = row.get("context", "")
        tags = row.get("tags", "")
        source_location = row.get("source_location") or {}
        source_excerpt = source_location.get("source_excerpt", "")
        message_range = source_location.get("message_range") or []
        file_path = row.get("file_path", "")

        typer.echo(f"  [{item_type}] {content[:100]}")
        if context:
            typer.echo(f"    {context[:120]}")
        if source_excerpt:
            range_text = ""
            if (
                isinstance(message_range, list)
                and len(message_range) == 2
                and all(isinstance(i, int) for i in message_range)
            ):
                range_text = f" (msg {message_range[0]}-{message_range[1]})"
            typer.echo(f"    quote: {source_excerpt[:160]}{range_text}")
        else:
            typer.echo("    quote: unavailable")
        if file_path:
            typer.echo(f"    file: {file_path}")
        if tags:
            typer.echo(f"    tags: {tags}")
        typer.echo()

    typer.echo(f"{len(results)} result(s).")
    conn.close()


@app.command()
def digest(
    target_date: str | None = typer.Option(None, "--date", "-d", help="Date (YYYY-MM-DD). Default: today"),
    since: str | None = typer.Option(None, "--since", "-s", help="Include items since date (7d, 2w, or YYYY-MM-DD)"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate daily knowledge digest."""
    _setup_logging(verbose)
    conn = init_db()

    if since:
        cutoff = _parse_since(since)
        since_date = cutoff.strftime("%Y-%m-%d")
        items = get_knowledge_since(conn, since_date)
        label = f"since {since_date}"
    else:
        d = target_date or str(date.today())
        items = get_knowledge_by_date(conn, d)
        label = d

    if not items:
        typer.echo(f"No knowledge items for {label}.")
        conn.close()
        raise typer.Exit()

    path = generate_digest(items, target_date=label)
    typer.echo(f"Digest written to {path}")

    conn.close()


@app.command()
def today(
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Show today's knowledge digest (for shell integration)."""
    _setup_logging(verbose)
    conn = init_db()

    d = str(date.today())
    items = get_knowledge_by_date(conn, d)

    if not items:
        conn.close()
        raise typer.Exit()

    # Print shell-friendly output for eval in .zshrc
    typer.echo(f"# DevKnowledge — {d}")
    for item in items[:10]:
        item_type = item.get("type", "")
        content = item.get("content", "")
        typer.echo(f"# [{item_type}] {content[:80]}")

    conn.close()


@app.command()
def status(
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Show extraction status."""
    _setup_logging(verbose)
    conn = init_db()

    info = get_status(conn)

    typer.echo("DevKnowledge Status")
    typer.echo("─" * 30)
    typer.echo(f"  Conversations: {info.get('total_conversations', 0)}")
    typer.echo(f"  Knowledge items: {info.get('knowledge_items', 0)}")

    failures = info.get("recent_failures", [])
    if failures:
        typer.echo(f"\n  Failed ({info.get('failed', 0)}):")
        for f in failures[:5]:
            typer.echo(f"    {Path(f['file_path']).name}: {f.get('error_message', 'unknown')}")

    conn.close()


@eval_app.command("run")
def eval_run(
    dataset: str | None = typer.Option(None, "--dataset", help="Path to eval dataset YAML"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run prompt evaluation against labeled dataset."""
    _setup_logging(verbose)
    config = _load_config()
    extractor = _get_extractor(config)

    metrics = run_eval(extractor, dataset_path=dataset)

    if not metrics:
        raise typer.Exit(code=1)


@app.command()
def init(
    uninstall: bool = typer.Option(False, "--uninstall", help="Remove shell integration"),
    notify: bool = typer.Option(False, "--notify", help="Install daily scan notification (macOS)"),
) -> None:
    """Install or remove shell integration."""
    if uninstall:
        msg = uninstall_shell()
        typer.echo(msg)
        return

    if notify:
        msg = init_notify()
        typer.echo(msg)
        return

    msg = init_shell()
    typer.echo(msg)
