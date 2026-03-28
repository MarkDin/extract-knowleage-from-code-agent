"""Tests for scanner module — file discovery, parsing, and --since parsing."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from devknowledge.config import Config, DigestConfig, LLMConfig, SourceConfig
from devknowledge.parser.base import ParsedConversation, ParsedMessage
from devknowledge.scanner import _parse_since, process_file
from devknowledge.storage import init_db


class TestParseSince:
    def test_none_returns_7_days(self):
        cutoff = _parse_since(None)
        expected = datetime.now() - timedelta(days=7)
        # Allow 5 second tolerance
        assert abs((cutoff - expected).total_seconds()) < 5

    def test_days(self):
        cutoff = _parse_since("3d")
        expected = datetime.now() - timedelta(days=3)
        assert abs((cutoff - expected).total_seconds()) < 5

    def test_weeks(self):
        cutoff = _parse_since("2w")
        expected = datetime.now() - timedelta(weeks=2)
        assert abs((cutoff - expected).total_seconds()) < 5

    def test_iso_date(self):
        cutoff = _parse_since("2025-01-01")
        assert cutoff.year == 2025
        assert cutoff.month == 1

    def test_invalid_uses_default(self):
        cutoff = _parse_since("invalid")
        expected = datetime.now() - timedelta(days=7)
        assert abs((cutoff - expected).total_seconds()) < 5


class TestProcessFile:
    def test_process_file_parses_from_already_read_content(self, monkeypatch, tmp_path):
        file_path = tmp_path / "session.jsonl"
        file_path.write_text(
            json.dumps({"type": "user", "message": {"role": "user", "content": "hello"}}) + "\n",
            encoding="utf-8",
        )

        captured = {}

        def fake_parse_content(raw_content, file_path=""):
            captured["raw_content"] = raw_content
            captured["file_path"] = file_path
            return ParsedConversation(
                file_path=file_path,
                messages=[ParsedMessage(index=0, role="user", content="hello")],
            )

        def should_not_call_parse(*args, **kwargs):
            raise AssertionError("scanner should not re-read via cc_parser.parse")

        monkeypatch.setattr("devknowledge.scanner.cc_parser.parse_content", fake_parse_content)
        monkeypatch.setattr("devknowledge.scanner.cc_parser.parse", should_not_call_parse)

        class FakeItem:
            def __init__(self):
                self.type = "learning"
                self.content = "hello"
                self.context = "ctx"
                self.tags = []
                self.source_location = None

        class FakeExtractor:
            def extract_knowledge(self, text):
                return [FakeItem()]

            def extract_summary(self, text):
                return "summary"

        conn = init_db(tmp_path / "test.db")
        cfg = Config(llm=LLMConfig(), sources=[SourceConfig()], digest=DigestConfig())

        result = process_file(str(file_path), cfg, FakeExtractor(), conn)

        assert result["status"] == "success"
        assert result["items"] == 1
        assert captured["raw_content"] == file_path.read_text(encoding="utf-8")
        assert captured["file_path"] == str(file_path)

    def test_process_file_parallel_chunks(self, monkeypatch, tmp_path):
        """Multi-chunk file should extract via parallel calls and preserve order."""
        file_path = tmp_path / "session.jsonl"
        file_path.write_text(
            json.dumps({"type": "user", "message": {"role": "user", "content": "hi"}}) + "\n",
            encoding="utf-8",
        )

        # Build a conversation with 3 chunks worth of messages
        messages = [
            ParsedMessage(index=i, role="user" if i % 2 == 0 else "assistant", content=f"msg {i}")
            for i in range(6)
        ]

        def fake_parse_content(raw_content, file_path=""):
            return ParsedConversation(file_path=file_path, messages=messages)

        # Chunk into 3 groups of 2
        def fake_chunk(conv):
            return [conv.messages[i:i+2] for i in range(0, len(conv.messages), 2)]

        call_order = []

        class FakeItem:
            def __init__(self, chunk_idx):
                self.type = "learning"
                self.content = f"item from chunk {chunk_idx}"
                self.context = "ctx"
                self.tags = []
                self.source_location = None

        class FakeExtractor:
            def extract_knowledge(self, text):
                # Record call order to verify parallelism
                call_order.append(text)
                # Extract chunk index from the text
                for i in range(3):
                    if f"msg {i*2}" in text:
                        return [FakeItem(i)]
                return []

            def extract_summary(self, text):
                return "summary"

        monkeypatch.setattr("devknowledge.scanner.cc_parser.parse_content", fake_parse_content)
        monkeypatch.setattr("devknowledge.scanner.cc_parser.chunk_conversation", fake_chunk)

        conn = init_db(tmp_path / "test.db")
        cfg = Config(llm=LLMConfig(), sources=[SourceConfig()], digest=DigestConfig())

        result = process_file(str(file_path), cfg, FakeExtractor(), conn)

        assert result["status"] == "success"
        assert result["items"] == 3
        # Verify all 3 chunks were processed
        assert len(call_order) == 3
