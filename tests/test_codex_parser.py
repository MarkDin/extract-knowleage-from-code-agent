"""Tests for the Codex JSONL parser."""

import json
import tempfile
from pathlib import Path

import pytest

from devknowledge.parser import codex


def _jsonl(*objs) -> str:
    return "\n".join(json.dumps(o, ensure_ascii=False) for o in objs)


class TestShouldProcess:
    def test_rollout_file(self):
        assert codex.should_process("/Users/me/.codex/sessions/2026/03/27/rollout-abc.jsonl")

    def test_skip_non_rollout(self):
        assert not codex.should_process("/Users/me/.codex/sessions/2026/03/27/other.jsonl")

    def test_skip_non_jsonl(self):
        assert not codex.should_process("/Users/me/.codex/sessions/2026/03/27/rollout-abc.json")


class TestParseContent:
    def test_user_message(self):
        content = _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "帮我修一下这个bug"}},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1
        assert result.messages[0].role == "user"
        assert result.messages[0].content == "帮我修一下这个bug"
        assert result.messages[0].index == 0

    def test_assistant_message(self):
        content = _jsonl(
            {"type": "response_item", "payload": {
                "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "好的，我来看看"}],
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1
        assert result.messages[0].role == "assistant"
        assert result.messages[0].content == "好的，我来看看"

    def test_skip_developer_messages(self):
        content = _jsonl(
            {"type": "response_item", "payload": {
                "type": "message", "role": "developer",
                "content": [{"type": "input_text", "text": "system prompt here"}],
            }},
        )
        result = codex.parse_content(content)
        assert result is None

    def test_skip_reasoning(self):
        content = _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}},
            {"type": "response_item", "payload": {
                "type": "reasoning", "content": None, "encrypted_content": "gAAAA...",
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1
        assert result.messages[0].role == "user"

    def test_skip_session_meta(self):
        content = _jsonl(
            {"type": "session_meta", "payload": {"id": "abc", "cwd": "/tmp"}},
        )
        result = codex.parse_content(content)
        assert result is None

    def test_skip_turn_context(self):
        content = _jsonl(
            {"type": "turn_context", "payload": {"turn_id": "abc"}},
        )
        result = codex.parse_content(content)
        assert result is None

    def test_skip_compacted(self):
        content = _jsonl(
            {"type": "compacted", "payload": {"message": ""}},
        )
        result = codex.parse_content(content)
        assert result is None

    def test_function_call_keeps_name(self):
        content = _jsonl(
            {"type": "response_item", "payload": {
                "type": "function_call", "name": "exec_command",
                "arguments": '{"cmd":"ls"}', "call_id": "call_abc",
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1
        assert result.messages[0].content == "[tool: exec_command]"

    def test_custom_tool_call_keeps_name(self):
        content = _jsonl(
            {"type": "response_item", "payload": {
                "type": "custom_tool_call", "name": "apply_patch",
                "call_id": "call_xyz",
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert result.messages[0].content == "[tool: apply_patch]"

    def test_skip_function_call_output(self):
        content = _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "run ls"}},
            {"type": "response_item", "payload": {
                "type": "function_call_output", "call_id": "call_abc",
                "output": "file1.txt\nfile2.txt",
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1
        assert result.messages[0].role == "user"

    def test_skip_user_in_response_item(self):
        """response_item with role=user is a duplicate of event_msg.user_message."""
        content = _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}},
            {"type": "response_item", "payload": {
                "type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1

    def test_full_conversation(self):
        content = _jsonl(
            {"type": "session_meta", "payload": {"id": "abc"}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "帮我修CORS问题"}},
            {"type": "response_item", "payload": {"type": "reasoning", "content": None}},
            {"type": "response_item", "payload": {
                "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "我来看看配置"}],
            }},
            {"type": "response_item", "payload": {
                "type": "function_call", "name": "exec_command",
                "arguments": '{"cmd":"cat vite.config.ts"}',
            }},
            {"type": "response_item", "payload": {
                "type": "function_call_output", "output": "export default...",
            }},
            {"type": "response_item", "payload": {
                "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "找到问题了，需要添加 proxy 配置"}],
            }},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 4
        assert result.messages[0].role == "user"
        assert result.messages[1].role == "assistant"
        assert result.messages[2].content == "[tool: exec_command]"
        assert result.messages[3].content == "找到问题了，需要添加 proxy 配置"
        assert result.metadata["source"] == "codex"

    def test_empty_content(self):
        assert codex.parse_content("") is None
        assert codex.parse_content("   \n  ") is None

    def test_malformed_json_skipped(self):
        content = "not valid json\n" + _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hello"}},
        )
        result = codex.parse_content(content)
        assert result is not None
        assert len(result.messages) == 1


class TestFormatForExtraction:
    def test_includes_annotations(self):
        content = _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "question"}},
            {"type": "response_item", "payload": {
                "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "answer"}],
            }},
        )
        conv = codex.parse_content(content)
        text = codex.format_for_extraction(conv)
        assert "[msg:0] [user]" in text
        assert "[msg:1] [assistant]" in text
        assert "question" in text
        assert "answer" in text


class TestChunkConversation:
    def test_small_conversation_no_chunk(self):
        content = _jsonl(
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hi"}},
        )
        conv = codex.parse_content(content)
        chunks = codex.chunk_conversation(conv)
        assert len(chunks) == 1

    def test_large_conversation_chunks(self):
        lines = [
            {"type": "event_msg", "payload": {"type": "user_message", "message": f"msg {i}"}}
            for i in range(250)
        ]
        content = _jsonl(*lines)
        conv = codex.parse_content(content)
        chunks = codex.chunk_conversation(conv, chunk_size=100)
        assert len(chunks) == 3
        assert len(chunks[0]) == 100
        assert len(chunks[1]) == 100
        assert len(chunks[2]) == 50
