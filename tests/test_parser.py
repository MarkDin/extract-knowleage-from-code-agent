"""Tests for Claude Code JSONL parser."""

import json
import tempfile
from pathlib import Path

import pytest

from devknowledge.parser.base import ParsedConversation, ParsedMessage
from devknowledge.parser.claude_code import (
    chunk_conversation,
    format_for_extraction,
    parse,
    should_process,
)


def _make_jsonl(messages):
    """Create a temp JSONL file with given messages."""
    tmpdir = tempfile.mkdtemp()
    fpath = Path(tmpdir) / "session.jsonl"
    with open(fpath, "w") as f:
        for msg in messages:
            f.write(json.dumps(msg) + "\n")
    return str(fpath)


def _user_msg(text):
    return {
        "type": "user",
        "message": {"role": "user", "content": text},
    }


def _assistant_msg(text):
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": text},
    }


def _assistant_tool_use(tool_name, tool_input):
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "name": tool_name, "input": tool_input},
            ],
        },
    }


def _tool_result(content):
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "tool_result", "content": content},
            ],
        },
    }


class TestShouldProcess:
    def test_normal_file(self):
        assert should_process("/path/to/session.jsonl") is True

    def test_skip_subagents(self):
        assert should_process("/path/session/subagents/sub.jsonl") is False

    def test_skip_non_jsonl(self):
        assert should_process("/path/file.txt") is False


class TestParse:
    def test_basic_conversation(self):
        fpath = _make_jsonl([
            _user_msg("hello"),
            _assistant_msg("hi there"),
        ])
        conv = parse(fpath)
        assert conv is not None
        assert len(conv.messages) == 2

    def test_skip_file_history(self):
        fpath = _make_jsonl([
            {"type": "file-history-snapshot", "files": {}},
            _user_msg("hello"),
        ])
        conv = parse(fpath)
        assert conv is not None
        assert len(conv.messages) == 1

    def test_skip_progress(self):
        fpath = _make_jsonl([
            {"type": "progress", "message": "thinking..."},
            _user_msg("hello"),
        ])
        conv = parse(fpath)
        assert len(conv.messages) == 1

    def test_skip_thinking_blocks(self):
        msg = {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "deep thoughts"},
                    {"type": "text", "text": "actual response"},
                ],
            },
        }
        fpath = _make_jsonl([msg])
        conv = parse(fpath)
        assert len(conv.messages) == 1
        assert "actual response" in conv.messages[0].content

    def test_empty_file(self):
        fpath = _make_jsonl([])
        conv = parse(fpath)
        assert conv is None

    def test_nonexistent_file(self):
        # parse() will raise FileNotFoundError from Path.read_text()
        with pytest.raises(FileNotFoundError):
            parse("/nonexistent/path.jsonl")

    def test_tool_use_stripped(self):
        fpath = _make_jsonl([
            _user_msg("read the file"),
            _assistant_tool_use("Read", {"file_path": "/foo.py"}),
            _tool_result("file contents here"),
            _assistant_msg("I see the issue."),
        ])
        conv = parse(fpath)
        assert conv is not None
        assert len(conv.messages) == 3
        # Tool use shows [tool: Read]
        assert "[tool: Read]" in conv.messages[1].content
        # Tool result payload is dropped entirely
        assert "[tool result]" not in format_for_extraction(conv)


class TestFormatForExtraction:
    def test_includes_annotations(self):
        conv = ParsedConversation(
            file_path="/test.jsonl",
            messages=[
                ParsedMessage(index=0, role="user", content="hello"),
                ParsedMessage(index=1, role="assistant", content="hi"),
            ],
        )
        text = format_for_extraction(conv)
        assert "[msg:0]" in text
        assert "[msg:1]" in text
        assert "hello" in text
        assert "hi" in text


class TestChunkConversation:
    def test_small_conversation_no_chunk(self):
        messages = [
            ParsedMessage(index=0, role="user", content="short message"),
            ParsedMessage(index=1, role="assistant", content="short reply"),
        ]
        conv = ParsedConversation(file_path="/test.jsonl", messages=messages)
        chunks = chunk_conversation(conv)
        assert len(chunks) == 1
        assert len(chunks[0]) == 2
