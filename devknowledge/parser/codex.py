"""OpenAI Codex JSONL parser — parse, filter, annotate conversations.

Real JSONL structure (confirmed from ~/.codex/sessions/):
  Path: ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl

  Top-level types:
    - event_msg: user_message, agent_message, task_started, task_complete, etc.
    - response_item: message (role: user/assistant/developer),
                     function_call, function_call_output,
                     custom_tool_call, custom_tool_call_output, reasoning
    - session_meta: session metadata
    - turn_context: turn-level context
    - compacted: context compression marker

  Preprocessing filters:
    - Keep: event_msg.user_message (user text),
            response_item.message[role=assistant] with output_text blocks
    - Tool calls: keep name only (function_call -> name, custom_tool_call -> name)
    - Skip: developer messages (system prompts), reasoning (encrypted),
            function_call_output/custom_tool_call_output (tool results),
            session_meta, turn_context, compacted, agent_message (duplicate of assistant)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .base import ParsedConversation, ParsedMessage

logger = logging.getLogger(__name__)

# Top-level types to skip entirely
SKIP_TOP_LEVEL = {"session_meta", "turn_context", "compacted"}

# response_item payload types to skip
SKIP_PAYLOAD_TYPES = {
    "reasoning",
    "function_call_output",
    "custom_tool_call_output",
}

# Maximum messages before treating conversation as too large for single extraction
MAX_MESSAGES_PER_CHUNK = 200


def should_process(file_path: str) -> bool:
    """Check if file should be processed. Only rollout-*.jsonl files."""
    path = Path(file_path)
    if path.suffix != ".jsonl":
        return False
    if not path.name.startswith("rollout-"):
        return False
    return True


def parse(file_path: str) -> ParsedConversation | None:
    """Parse a Codex JSONL file into a ParsedConversation."""
    if not should_process(file_path):
        return None

    raw_content = Path(file_path).read_text(encoding="utf-8")
    return parse_content(raw_content, file_path=file_path)


def parse_content(raw_content: str, file_path: str = "") -> ParsedConversation | None:
    """Parse already-read JSONL content into a ParsedConversation.

    Returns None if content is empty or contains no processable messages.
    """
    if not raw_content.strip():
        return None

    messages: list[ParsedMessage] = []
    msg_index = 0
    line_num = 0

    for line_num, line in enumerate(raw_content.splitlines(), 1):
        line = line.strip()
        if not line:
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed JSON line %d in %s", line_num, file_path)
            continue

        top_type = obj.get("type", "")
        if top_type in SKIP_TOP_LEVEL:
            continue

        payload = obj.get("payload", {})
        payload_type = payload.get("type", "")

        if payload_type in SKIP_PAYLOAD_TYPES:
            continue

        # event_msg.user_message — user's input text
        if top_type == "event_msg" and payload_type == "user_message":
            text = payload.get("message", "").strip()
            if text:
                messages.append(ParsedMessage(
                    index=msg_index,
                    role="user",
                    content=text,
                    raw_type="event_msg.user_message",
                ))
                msg_index += 1
            continue

        # response_item.message — actual conversation messages
        if top_type == "response_item" and payload_type == "message":
            role = payload.get("role", "")

            # Skip developer messages (system prompts)
            if role == "developer":
                continue

            # Skip user messages from response_item (duplicates of event_msg.user_message)
            if role == "user":
                continue

            if role == "assistant":
                content_blocks = payload.get("content", [])
                if not isinstance(content_blocks, list):
                    continue

                parts: list[str] = []
                for block in content_blocks:
                    block_type = block.get("type", "")
                    if block_type == "output_text":
                        text = block.get("text", "").strip()
                        if text:
                            parts.append(text)

                combined = "\n".join(parts)
                if combined.strip():
                    messages.append(ParsedMessage(
                        index=msg_index,
                        role="assistant",
                        content=combined,
                        raw_type="response_item.message",
                    ))
                    msg_index += 1
            continue

        # function_call / custom_tool_call — keep tool name only
        if top_type == "response_item" and payload_type in ("function_call", "custom_tool_call"):
            name = payload.get("name", "")
            if name:
                messages.append(ParsedMessage(
                    index=msg_index,
                    role="assistant",
                    content=f"[tool: {name}]",
                    raw_type=f"response_item.{payload_type}",
                ))
                msg_index += 1
            continue

    if not messages:
        return None

    return ParsedConversation(
        file_path=file_path,
        messages=messages,
        metadata={"source": "codex", "line_count": line_num},
    )


def format_for_extraction(conversation: ParsedConversation, start: int = 0, limit: int | None = None) -> str:
    """Format parsed messages for LLM extraction with [msg:N] annotations."""
    msgs = conversation.messages[start:]
    if limit is not None:
        msgs = msgs[:limit]

    parts: list[str] = []
    for msg in msgs:
        parts.append(f"[msg:{msg.index}] [{msg.role}]\n{msg.content}")

    return "\n\n".join(parts)


def chunk_conversation(conversation: ParsedConversation, chunk_size: int = MAX_MESSAGES_PER_CHUNK) -> list[list[ParsedMessage]]:
    """Split conversation into chunks for LLM processing."""
    messages = conversation.messages
    if len(messages) <= chunk_size:
        return [list(messages)]

    chunks: list[list[ParsedMessage]] = []
    for i in range(0, len(messages), chunk_size):
        chunks.append(list(messages[i : i + chunk_size]))
    return chunks
