"""SQLite storage — schema init, dual FTS5 indexes, CRUD operations.

Key decisions from eng review:
  - conversation.id = SHA256(file_path)
  - Dual FTS5: unicode61 (BM25 ranking) + trigram (CJK substring matching)
  - content_hash: SHA256(f'{conversation_id}:{type}:{content_normalized}')
    where normalized = strip + collapse whitespace (no lowercase)
  - File-read race fix: read content first, hash the read bytes
  - DELETE triggers sync both FTS indexes
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH

SCHEMA_V1 = """
-- Schema version tracking
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- conversations: one row per JSONL file
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    source TEXT,
    file_path TEXT,
    summary TEXT,
    created_at TIMESTAMP,
    processed_at TIMESTAMP,
    file_hash TEXT,
    status TEXT DEFAULT 'success',
    error_message TEXT
);

-- knowledge items: extracted knowledge entries
CREATE TABLE IF NOT EXISTS knowledge_items (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT REFERENCES conversations(id),
    type TEXT,
    content TEXT,
    context TEXT,
    tags TEXT,
    source_location TEXT,
    content_hash TEXT,
    created_at TIMESTAMP,
    UNIQUE(content_hash)
);

-- FTS index 1: unicode61 tokenizer for BM25 ranking
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    content,
    context,
    tags,
    content='knowledge_items',
    content_rowid='id',
    tokenize='unicode61'
);

-- FTS index 2: trigram tokenizer for CJK substring matching
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts_cjk USING fts5(
    content,
    context,
    tags,
    content='knowledge_items',
    content_rowid='id',
    tokenize='trigram'
);

-- Triggers: sync both FTS indexes on INSERT
CREATE TRIGGER IF NOT EXISTS knowledge_ai AFTER INSERT ON knowledge_items BEGIN
    INSERT INTO knowledge_fts(rowid, content, context, tags)
    VALUES (new.id, new.content, new.context, new.tags);
    INSERT INTO knowledge_fts_cjk(rowid, content, context, tags)
    VALUES (new.id, new.content, new.context, new.tags);
END;

-- Triggers: sync both FTS indexes on DELETE
CREATE TRIGGER IF NOT EXISTS knowledge_ad AFTER DELETE ON knowledge_items BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, content, context, tags)
    VALUES ('delete', old.id, old.content, old.context, old.tags);
    INSERT INTO knowledge_fts_cjk(knowledge_fts_cjk, rowid, content, context, tags)
    VALUES ('delete', old.id, old.content, old.context, old.tags);
END;
"""


def compute_conversation_id(file_path: str) -> str:
    """conversation.id = SHA256(file_path) — stable file-to-record mapping."""
    return hashlib.sha256(file_path.encode()).hexdigest()[:40]


def compute_content_hash(conversation_id: str, item_type: str, content: str) -> str:
    """content_hash for dedup. normalized = strip + collapse whitespace, NO lowercase."""
    normalized = " ".join(content.strip().split())
    raw = f"{conversation_id}:{item_type}:{normalized}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


def compute_file_hash(content: bytes) -> str:
    """Hash file content bytes (file-read race fix: read first, hash the read bytes)."""
    return hashlib.sha256(content).hexdigest()


def init_db(db_path: Path | None = None) -> sqlite3.Connection:
    """Initialize database and return connection."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA_V1)
    # Record schema version
    conn.execute(
        "INSERT OR IGNORE INTO schema_version (version) VALUES (1)"
    )
    conn.commit()
    return conn


class Storage:
    """Thread-safe wrapper around SQLite connection.

    Uses a write lock to serialize mutations. WAL mode allows concurrent reads.
    """

    def __init__(self, db_path: Path | None = None):
        self.conn = init_db(db_path)
        self._write_lock = threading.Lock()

    def upsert_conversation(self, **kwargs) -> str:
        with self._write_lock:
            return upsert_conversation(self.conn, **kwargs)

    def delete_knowledge_for_conversation(self, conv_id: str) -> int:
        with self._write_lock:
            return delete_knowledge_for_conversation(self.conn, conv_id)

    def insert_knowledge_item(self, **kwargs) -> int | None:
        with self._write_lock:
            return insert_knowledge_item(self.conn, **kwargs)

    def get_conversation_by_path(self, file_path: str) -> dict | None:
        return get_conversation_by_path(self.conn, file_path)

    def search_knowledge(self, **kwargs) -> list[dict]:
        return search_knowledge(self.conn, **kwargs)

    def get_knowledge_since(self, since: str) -> list[dict]:
        return get_knowledge_since(self.conn, since)

    def get_knowledge_by_date(self, date: str) -> list[dict]:
        return get_knowledge_by_date(self.conn, date)

    def get_status(self) -> dict:
        return get_status(self.conn)

    def get_failed_conversations(self) -> list[dict]:
        return get_failed_conversations(self.conn)

    def close(self) -> None:
        self.conn.close()


def upsert_conversation(
    conn: sqlite3.Connection,
    file_path: str,
    file_hash: str,
    source: str = "claude-code",
    summary: str | None = None,
    status: str = "success",
    error_message: str | None = None,
) -> str:
    """Insert or update a conversation record. Returns conversation ID."""
    conv_id = compute_conversation_id(file_path)
    now = datetime.now(timezone.utc).isoformat()

    conn.execute(
        """INSERT INTO conversations (id, source, file_path, summary, created_at, processed_at, file_hash, status, error_message)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
               summary=excluded.summary,
               processed_at=excluded.processed_at,
               file_hash=excluded.file_hash,
               status=excluded.status,
               error_message=excluded.error_message""",
        (conv_id, source, file_path, summary, now, now, file_hash, status, error_message),
    )
    conn.commit()
    return conv_id


def delete_knowledge_for_conversation(conn: sqlite3.Connection, conv_id: str) -> int:
    """Delete all knowledge items for a conversation. FTS triggers auto-sync."""
    cursor = conn.execute(
        "DELETE FROM knowledge_items WHERE conversation_id = ?", (conv_id,)
    )
    conn.commit()
    return cursor.rowcount


def insert_knowledge_item(
    conn: sqlite3.Connection,
    conversation_id: str,
    item_type: str,
    content: str,
    context: str,
    tags: list[str],
    source_location: dict[str, Any],
) -> int | None:
    """Insert a single knowledge item. Returns row ID or None if duplicate."""
    content_hash = compute_content_hash(conversation_id, item_type, content)
    now = datetime.now(timezone.utc).isoformat()
    tags_json = json.dumps(tags, ensure_ascii=False)
    location_json = json.dumps(source_location, ensure_ascii=False)

    try:
        cursor = conn.execute(
            """INSERT INTO knowledge_items (conversation_id, type, content, context, tags, source_location, content_hash, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (conversation_id, item_type, content, context, tags_json, location_json, content_hash, now),
        )
        conn.commit()
        return cursor.lastrowid
    except sqlite3.IntegrityError as e:
        if "content_hash" in str(e):
            # Duplicate content_hash — skip silently
            return None
        # Foreign key or other constraint failure — re-raise
        raise


def get_conversation_by_path(conn: sqlite3.Connection, file_path: str) -> dict | None:
    """Get conversation record by file path."""
    conv_id = compute_conversation_id(file_path)
    row = conn.execute(
        "SELECT id, file_path, file_hash, status, summary, error_message FROM conversations WHERE id = ?",
        (conv_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "id": row[0],
        "file_path": row[1],
        "file_hash": row[2],
        "status": row[3],
        "summary": row[4],
        "error_message": row[5],
    }


def search_knowledge(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 20,
    type_filter: str | None = None,
) -> list[dict]:
    """Search knowledge using both FTS indexes, merge and deduplicate."""
    candidate_limit = max(limit * 5, 50) if type_filter else limit

    # Search unicode61 index (BM25 ranking)
    bm25_results = _search_fts(
        conn, "knowledge_fts", query, candidate_limit, type_filter=type_filter
    )
    # Search trigram index (CJK substring matching)
    cjk_results = _search_fts(
        conn, "knowledge_fts_cjk", query, candidate_limit, type_filter=type_filter
    )

    # Merge by ID, prefer BM25 result (better ranking)
    seen: dict[int, dict] = {}
    for r in bm25_results + cjk_results:
        if r["id"] not in seen:
            seen[r["id"]] = r

    return list(seen.values())[:limit]


def _search_fts(
    conn: sqlite3.Connection,
    table: str,
    query: str,
    limit: int,
    type_filter: str | None = None,
) -> list[dict]:
    """Search a single FTS table."""
    # Escape special FTS5 characters
    safe_query = query.replace('"', '""')

    rows = conn.execute(
        f"""
        SELECT ki.id, ki.type, ki.content, ki.context, ki.tags, ki.source_location,
               ki.conversation_id, c.file_path
        FROM {table} ft
        JOIN knowledge_items ki ON ki.id = ft.rowid
        JOIN conversations c ON c.id = ki.conversation_id
        WHERE {table} MATCH ?
          AND (? IS NULL OR ki.type = ?)
        ORDER BY ft.rank
        LIMIT ?
        """,
        (f'"{safe_query}"', type_filter, type_filter, limit),
    ).fetchall()

    results = []
    for row in rows:
        results.append({
            "id": row[0],
            "type": row[1],
            "content": row[2],
            "context": row[3],
            "tags": json.loads(row[4]) if row[4] else [],
            "source_location": json.loads(row[5]) if row[5] else {},
            "conversation_id": row[6],
            "file_path": row[7],
        })
    return results


def get_knowledge_by_date(
    conn: sqlite3.Connection,
    date: str,
) -> list[dict]:
    """Get all knowledge items for a specific date (based on processed_at)."""
    rows = conn.execute(
        """
        SELECT ki.type, ki.content, ki.context, ki.tags, ki.source_location
        FROM knowledge_items ki
        JOIN conversations c ON c.id = ki.conversation_id
        WHERE DATE(c.processed_at) = ?
        ORDER BY ki.type, ki.created_at
        """,
        (date,),
    ).fetchall()

    return [
        {
            "type": r[0],
            "content": r[1],
            "context": r[2],
            "tags": json.loads(r[3]) if r[3] else [],
            "source_location": json.loads(r[4]) if r[4] else {},
        }
        for r in rows
    ]


def get_knowledge_since(
    conn: sqlite3.Connection,
    since: str,
) -> list[dict]:
    """Get all knowledge items processed since a date (inclusive)."""
    rows = conn.execute(
        """
        SELECT ki.type, ki.content, ki.context, ki.tags, ki.source_location
        FROM knowledge_items ki
        JOIN conversations c ON c.id = ki.conversation_id
        WHERE DATE(c.processed_at) >= ?
        ORDER BY DATE(c.processed_at) DESC, ki.type, ki.created_at
        """,
        (since,),
    ).fetchall()

    return [
        {
            "type": r[0],
            "content": r[1],
            "context": r[2],
            "tags": json.loads(r[3]) if r[3] else [],
            "source_location": json.loads(r[4]) if r[4] else {},
        }
        for r in rows
    ]


def get_status(conn: sqlite3.Connection) -> dict:
    """Get knowledge base health statistics."""
    total = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    success = conn.execute("SELECT COUNT(*) FROM conversations WHERE status='success'").fetchone()[0]
    failed = conn.execute("SELECT COUNT(*) FROM conversations WHERE status='failed'").fetchone()[0]
    skipped = conn.execute("SELECT COUNT(*) FROM conversations WHERE status='skipped'").fetchone()[0]
    knowledge_count = conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0]

    recent_failures = conn.execute(
        """SELECT file_path, error_message, processed_at
           FROM conversations WHERE status='failed'
           ORDER BY processed_at DESC LIMIT 10"""
    ).fetchall()

    return {
        "total_conversations": total,
        "success": success,
        "failed": failed,
        "skipped": skipped,
        "knowledge_items": knowledge_count,
        "recent_failures": [
            {"file_path": r[0], "error_message": r[1], "processed_at": r[2]}
            for r in recent_failures
        ],
    }


def get_failed_conversations(conn: sqlite3.Connection) -> list[dict]:
    """Get all failed conversations for retry."""
    rows = conn.execute(
        "SELECT id, file_path FROM conversations WHERE status='failed'"
    ).fetchall()
    return [{"id": r[0], "file_path": r[1]} for r in rows]
