"""Tests for storage module — SQLite, FTS5, CRUD."""

import tempfile
from pathlib import Path

import pytest

from devknowledge.storage import (
    compute_content_hash,
    compute_conversation_id,
    delete_knowledge_for_conversation,
    get_conversation_by_path,
    get_failed_conversations,
    get_knowledge_by_date,
    get_status,
    init_db,
    insert_knowledge_item,
    search_knowledge,
    upsert_conversation,
)


@pytest.fixture
def db(tmp_path):
    """Create a fresh in-memory-ish DB for each test."""
    db_path = tmp_path / "test.db"
    conn = init_db(db_path)
    yield conn
    conn.close()


def _seed_conversation(conn, file_path="/test/chat.jsonl", status="success"):
    """Helper to insert a conversation."""
    return upsert_conversation(
        conn, file_path=file_path, file_hash="abc123", status=status,
    )


def _seed_item(conn, conv_id, item_type="problem", content="fix login bug", tags=None):
    """Helper to insert a knowledge item."""
    return insert_knowledge_item(
        conn,
        conversation_id=conv_id,
        item_type=item_type,
        content=content,
        context="test context",
        tags=tags or ["test"],
        source_location={},
    )


class TestSchema:
    def test_init_creates_tables(self, db):
        result = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='knowledge_items'"
        ).fetchone()
        assert result is not None

    def test_init_idempotent(self, tmp_path):
        db_path = tmp_path / "test.db"
        conn1 = init_db(db_path)
        conn1.close()
        conn2 = init_db(db_path)
        conn2.close()
        # No error = pass


class TestConversationId:
    def test_stable_id(self):
        id1 = compute_conversation_id("/foo/bar.jsonl")
        id2 = compute_conversation_id("/foo/bar.jsonl")
        assert id1 == id2
        assert len(id1) == 40

    def test_different_paths(self):
        assert compute_conversation_id("/a") != compute_conversation_id("/b")


class TestContentHash:
    def test_dedup(self):
        h1 = compute_content_hash("conv1", "problem", "fix bug")
        h2 = compute_content_hash("conv1", "problem", "fix bug")
        assert h1 == h2

    def test_different_content(self):
        h1 = compute_content_hash("conv1", "problem", "fix bug A")
        h2 = compute_content_hash("conv1", "problem", "fix bug B")
        assert h1 != h2

    def test_whitespace_normalized(self):
        h1 = compute_content_hash("c", "t", "  fix   bug  ")
        h2 = compute_content_hash("c", "t", "fix bug")
        assert h1 == h2

    def test_case_sensitive(self):
        """No lowercase normalization — case matters."""
        h1 = compute_content_hash("c", "t", "Fix Bug")
        h2 = compute_content_hash("c", "t", "fix bug")
        assert h1 != h2


class TestUpsertConversation:
    def test_insert(self, db):
        conv_id = _seed_conversation(db)
        assert len(conv_id) == 40

    def test_upsert_updates(self, db):
        _seed_conversation(db)
        conv_id = upsert_conversation(
            db, file_path="/test/chat.jsonl", file_hash="new_hash", summary="updated",
        )
        row = get_conversation_by_path(db, "/test/chat.jsonl")
        assert row["file_hash"] == "new_hash"
        assert row["summary"] == "updated"


class TestKnowledgeItems:
    def test_insert_item(self, db):
        conv_id = _seed_conversation(db)
        row_id = _seed_item(db, conv_id)
        assert row_id is not None

    def test_dedup_skips(self, db):
        conv_id = _seed_conversation(db)
        _seed_item(db, conv_id, content="same content")
        row_id2 = _seed_item(db, conv_id, content="same content")
        assert row_id2 is None

    def test_delete_for_conversation(self, db):
        conv_id = _seed_conversation(db)
        _seed_item(db, conv_id)
        _seed_item(db, conv_id, content="another item")
        deleted = delete_knowledge_for_conversation(db, conv_id)
        assert deleted == 2


class TestSearch:
    def test_basic_search(self, db):
        conv_id = _seed_conversation(db)
        _seed_item(db, conv_id, content="fix login authentication bug")
        results = search_knowledge(db, "authentication")
        assert len(results) >= 1
        assert "authentication" in results[0]["content"]

    def test_no_results(self, db):
        results = search_knowledge(db, "nonexistent")
        assert results == []

    def test_cjk_search(self, db):
        conv_id = _seed_conversation(db)
        _seed_item(db, conv_id, content="解决登录认证问题")
        # trigram tokenizer needs >= 3 chars for match
        results = search_knowledge(db, "登录认证")
        assert len(results) >= 1

    def test_type_filter_applies_before_limit(self, db):
        conv_id = _seed_conversation(db)
        for i in range(5):
            _seed_item(db, conv_id, item_type="solution", content=f"auth issue solution {i}")
        _seed_item(db, conv_id, item_type="problem", content="auth issue target problem")

        results = search_knowledge(db, "auth issue", limit=3, type_filter="problem")

        assert len(results) == 1
        assert results[0]["type"] == "problem"

    def test_type_filter_returns_only_matching_type(self, db):
        conv_id = _seed_conversation(db)
        _seed_item(db, conv_id, item_type="problem", content="auth issue")
        _seed_item(db, conv_id, item_type="solution", content="auth issue resolved")

        results = search_knowledge(db, "auth issue", type_filter="solution")

        assert len(results) == 1
        assert results[0]["type"] == "solution"


class TestStatus:
    def test_empty_status(self, db):
        status = get_status(db)
        assert status["total_conversations"] == 0
        assert status["knowledge_items"] == 0

    def test_with_data(self, db):
        _seed_conversation(db)
        conv_id = compute_conversation_id("/test/chat.jsonl")
        _seed_item(db, conv_id)
        status = get_status(db)
        assert status["total_conversations"] == 1
        assert status["knowledge_items"] == 1


class TestFailedConversations:
    def test_returns_failed(self, db):
        _seed_conversation(db, status="failed")
        failed = get_failed_conversations(db)
        assert len(failed) == 1

    def test_skips_success(self, db):
        _seed_conversation(db, status="success")
        failed = get_failed_conversations(db)
        assert len(failed) == 0
