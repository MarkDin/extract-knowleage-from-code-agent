"""File scanner — discover, hash, and process conversation files.

Key decisions from eng review:
  - Glob: ~/.claude/projects/*/*.jsonl (top-level only, skip subagents/)
  - File-read race fix: read content first, hash the read bytes
  - Incremental: skip unchanged (by file_hash), delete+re-extract changed
"""

from __future__ import annotations

import glob as globmod
import hashlib
import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from .config import Config
from .extractor import Extractor
from .parser import claude_code as cc_parser
from .parser import codex as codex_parser
from .storage import (
    Storage,
    compute_conversation_id,
    delete_knowledge_for_conversation,
    get_conversation_by_path,
    insert_knowledge_item,
    upsert_conversation,
)

logger = logging.getLogger(__name__)

# Map source name to parser module
_PARSERS = {
    "claude-code": cc_parser,
    "codex": codex_parser,
}


def _get_parser(source_name: str):
    """Get parser module for a source name. Falls back to claude-code."""
    return _PARSERS.get(source_name, cc_parser)


def detect_source(file_path: str) -> str:
    """Detect source type from file path."""
    if "/.codex/" in file_path or file_path.startswith(str(Path.home() / ".codex")):
        return "codex"
    return "claude-code"


def scan_sources(config: Config, since: str | None = None) -> list[str]:
    """Discover JSONL files from configured sources.

    Args:
        config: App config.
        since: ISO date string or relative time (7d, 2w) to filter by mtime.

    Returns:
        List of JSONL file paths.
    """
    cutoff = _parse_since(since)
    files: list[str] = []

    for source in config.sources:
        if not source.enabled:
            continue
        parser = _get_parser(source.name)
        for pattern in source.paths:
            expanded = os.path.expanduser(pattern)
            # Pattern like ~/.claude/projects/*/ -> glob */*.jsonl (top-level only)
            if expanded.endswith("/"):
                # Expand glob in the base path (e.g. ~/.claude/projects/*)
                base_glob = expanded.rstrip("/")
                matched_dirs = sorted(globmod.glob(base_glob))
                for project_dir in matched_dirs:
                    project_path = Path(project_dir)
                    if not project_path.is_dir():
                        continue
                    # Find *.jsonl at top level of each matched project dir
                    for jsonl in sorted(project_path.glob("*.jsonl")):
                        if not parser.should_process(str(jsonl)):
                            continue
                        if cutoff and _file_mtime(jsonl) < cutoff:
                            continue
                        files.append(str(jsonl))
            else:
                # Direct path or glob pattern
                p = Path(expanded)
                parent = p.parent
                name = p.name
                for jsonl in sorted(parent.glob(name)):
                    if not parser.should_process(str(jsonl)):
                        continue
                    if cutoff and _file_mtime(jsonl) < cutoff:
                        continue
                    files.append(str(jsonl))

    return files


def process_file(
    file_path: str,
    config: Config,
    extractor: Extractor,
    storage: Storage | sqlite3.Connection,
    force: bool = False,
) -> dict:
    """Process a single JSONL file: parse, extract, store.

    File-read race fix: read content into memory first, then hash those bytes.

    Args:
        storage: Storage instance (thread-safe) or raw sqlite3.Connection.

    Returns dict with status and stats.
    """
    # Unwrap Storage or use raw conn for backward compat
    is_storage = isinstance(storage, Storage)
    store: Storage = storage if is_storage else None  # type: ignore[assignment]
    conn: sqlite3.Connection = storage.conn if is_storage else storage  # type: ignore[union-attr]

    def _upsert(**kwargs):
        if is_storage:
            return store.upsert_conversation(**kwargs)
        return upsert_conversation(conn, **kwargs)

    def _get_conv(path: str):
        if is_storage:
            return store.get_conversation_by_path(path)
        return get_conversation_by_path(conn, path)

    def _delete_knowledge(conv_id: str):
        if is_storage:
            return store.delete_knowledge_for_conversation(conv_id)
        return delete_knowledge_for_conversation(conn, conv_id)

    def _insert_item(**kwargs):
        if is_storage:
            return store.insert_knowledge_item(**kwargs)
        return insert_knowledge_item(conn, **kwargs)

    # 1. Read content and compute hash (race-safe: read once, hash the read bytes)
    try:
        content_bytes = Path(file_path).read_bytes()
        content_text = content_bytes.decode("utf-8")
    except OSError as e:
        logger.error("Failed to read %s: %s", file_path, e)
        return {"status": "skipped", "error": str(e), "items": 0}
    except UnicodeDecodeError as e:
        logger.error("Failed to decode %s as UTF-8: %s", file_path, e)
        _upsert(
            file_path=file_path, file_hash="",
            status="skipped", error_message=f"Invalid UTF-8: {e}",
        )
        return {"status": "skipped", "error": str(e), "items": 0}

    file_hash = hashlib.sha256(content_bytes).hexdigest()

    # 2. Check if already processed and unchanged
    if not force:
        existing = _get_conv(file_path)
        if existing and existing["file_hash"] == file_hash:
            return {"status": "unchanged", "items": 0}

    # 3. Delete old knowledge if re-processing
    conv_id = compute_conversation_id(file_path)
    if existing := _get_conv(file_path):
        deleted = _delete_knowledge(conv_id)
        if deleted:
            logger.info("Deleted %d old knowledge items for %s", deleted, file_path)

    # 4. Parse (detect parser from file path)
    source = detect_source(file_path)
    parser = _get_parser(source)
    conversation = parser.parse_content(content_text, file_path=file_path)
    if conversation is None:
        _upsert(
            file_path=file_path, file_hash=file_hash,
            status="skipped", error_message="No processable messages",
        )
        return {"status": "skipped", "items": 0}

    # 5. Extract knowledge (chunked) + summary (full)
    all_items = []
    try:
        # Knowledge extraction (chunked, parallel)
        chunks = parser.chunk_conversation(conversation)
        if len(chunks) <= 1:
            # Single chunk — no need for thread overhead
            chunk_conv = conversation.__class__(
                file_path=conversation.file_path,
                messages=chunks[0] if chunks else [],
                metadata=conversation.metadata,
            )
            text = parser.format_for_extraction(chunk_conv)
            all_items = extractor.extract_knowledge(text)
        else:
            # Multiple chunks — parallel LLM calls
            def _extract_chunk(idx: int, chunk):
                chunk_conv = conversation.__class__(
                    file_path=conversation.file_path,
                    messages=chunk,
                    metadata=conversation.metadata,
                )
                text = parser.format_for_extraction(chunk_conv)
                return idx, extractor.extract_knowledge(text)

            with ThreadPoolExecutor(max_workers=min(len(chunks), 4)) as pool:
                futures = [
                    pool.submit(_extract_chunk, i, chunk)
                    for i, chunk in enumerate(chunks)
                ]
                # Collect results in chunk order
                results: dict[int, list] = {}
                for future in as_completed(futures):
                    idx, items = future.result()
                    results[idx] = items
                for idx in sorted(results):
                    all_items.extend(results[idx])

        # Summary (full conversation, separate call)
        full_text = parser.format_for_extraction(conversation)
        summary = extractor.extract_summary(full_text)
    except Exception as e:
        logger.error("LLM extraction failed for %s: %s", file_path, e)
        _upsert(
            file_path=file_path, file_hash=file_hash,
            status="failed", error_message=str(e),
        )
        return {"status": "failed", "error": str(e), "items": 0}

    # 6. Upsert conversation FIRST so foreign key exists for knowledge items
    _upsert(
        file_path=file_path, file_hash=file_hash,
        source=source, summary=summary, status="success",
    )

    # 7. Store knowledge items
    stored = 0
    for item in all_items:
        row_id = _insert_item(
            conversation_id=conv_id,
            item_type=item.type,
            content=item.content,
            context=item.context,
            tags=item.tags,
            source_location=item.source_location.model_dump() if item.source_location else {},
        )
        if row_id is not None:
            stored += 1

    logger.info("Processed %s: %d knowledge items extracted", file_path, stored)
    return {"status": "success", "items": stored, "summary": summary}


def process_files_batch(
    files: list[str],
    config: Config,
    extractor: Extractor,
    storage: Storage,
    force: bool = False,
    max_workers: int = 4,
    on_complete: Callable[[int, str, dict], None] | None = None,
) -> list[dict]:
    """Process multiple files concurrently using ThreadPoolExecutor.

    Args:
        files: List of file paths to process.
        config: App config.
        extractor: LLM extractor instance.
        storage: Thread-safe Storage instance.
        force: Force re-processing.
        max_workers: Max concurrent workers.
        on_complete: Optional callback(index, file_path, result) called as each file finishes.

    Returns:
        List of result dicts in the same order as files.
    """
    workers = min(len(files), max_workers)
    if workers <= 1:
        # Single file — no thread overhead
        results = []
        for i, f in enumerate(files):
            result = process_file(f, config, extractor, storage, force=force)
            if on_complete:
                on_complete(i, f, result)
            results.append(result)
        return results

    results: dict[int, dict] = {}

    def _process(index: int, fpath: str) -> tuple[int, dict]:
        return index, process_file(fpath, config, extractor, storage, force=force)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process, i, f) for i, f in enumerate(files)]
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            if on_complete:
                on_complete(idx, files[idx], result)

    return [results[i] for i in range(len(files))]


def _parse_since(since: str | None) -> datetime | None:
    """Parse --since argument to datetime cutoff."""
    if since is None:
        # Default: last 7 days
        return datetime.now() - timedelta(days=7)

    # Relative time: 7d, 2w
    if since.endswith("d") and since[:-1].isdigit():
        return datetime.now() - timedelta(days=int(since[:-1]))
    if since.endswith("w") and since[:-1].isdigit():
        return datetime.now() - timedelta(weeks=int(since[:-1]))

    # ISO date
    try:
        return datetime.fromisoformat(since)
    except ValueError:
        logger.warning("Invalid --since value: %s, using default 7 days", since)
        return datetime.now() - timedelta(days=7)


def _file_mtime(path: Path) -> datetime:
    """Get file modification time as datetime."""
    return datetime.fromtimestamp(path.stat().st_mtime)
