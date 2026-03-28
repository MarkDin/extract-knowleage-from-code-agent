"""Claude Code JSONL parser — parse, filter, annotate conversations.

Real JSONL structure (confirmed from ~/.claude/projects/):
  Top-level types: user, assistant, file-history-snapshot, progress, last-prompt
  Content block types: text, thinking, tool_use, tool_result
  Path: ~/.claude/projects/{encoded-project-path}/{session-uuid}.jsonl
  Subagents: {session-uuid}/subagents/*.jsonl (SKIP these)

Preprocessing filters:
  - Skip top-level: file-history-snapshot, progress, last-prompt
  - Skip content blocks: thinking
  - Strip tool payload: keep tool name only (tool_use -> name, drop tool_result content)
  - Keep: user messages (string content), assistant text blocks
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .base import ParsedConversation, ParsedMessage

logger = logging.getLogger(__name__)

# Top-level types to skip entirely
SKIP_TOP_LEVEL = {"file-history-snapshot", "progress", "last-prompt"}

# Content block types to skip
SKIP_BLOCK_TYPES = {"thinking"}

# Maximum messages before treating conversation as too large for single extraction
MAX_MESSAGES_PER_CHUNK = 200


def should_process(file_path: str) -> bool:
    """Check if file should be processed. Skip subagents/ dirs, non-JSONL."""
    path = Path(file_path)
    if path.suffix != ".jsonl":
        return False
    if "subagents" in path.parts:
        return False
    return True


def parse(file_path: str) -> ParsedConversation | None:
    """Parse a Claude Code JSONL file into a ParsedConversation."""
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

    for line_num, line in enumerate(raw_content.splitlines(), 1):
        line = line.strip()
        if not line:
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed JSON line %d in %s", line_num, file_path)
            continue

        top_type = obj.get("type")
        if top_type in SKIP_TOP_LEVEL:
            continue

        if top_type not in ("user", "assistant"):
            continue

        # Extract message content
        msg = obj.get("message")
        if msg is None:
            continue

        role = msg.get("role", top_type)
        content = msg.get("content")

        # User messages: content is a string
        if isinstance(content, str):
            text = content.strip()
            if text:
                messages.append(ParsedMessage(
                    index=msg_index,
                    role=role,
                    content=text,
                    raw_type=top_type,
                ))
                msg_index += 1
            continue

        # Assistant messages: content is a list of blocks
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                block_type = block.get("type", "")

                if block_type in SKIP_BLOCK_TYPES:
                    continue

                if block_type == "text":
                    text = block.get("text", "").strip()
                    if text:
                        parts.append(text)

                elif block_type == "tool_use":
                    name = block.get("name", "")
                    if name:
                        parts.append(f"[tool: {name}]")

                elif block_type == "tool_result":
                    # Strip tool_result payload entirely to reduce noise.
                    continue

            combined = "\n".join(parts)
            if combined.strip():
                messages.append(ParsedMessage(
                    index=msg_index,
                    role=role,
                    content=combined,
                    raw_type=top_type,
                ))
                msg_index += 1

    if not messages:
        return None

    return ParsedConversation(
        file_path=file_path,
        messages=messages,
        metadata={"source": "claude-code", "line_count": line_num},
    )


def format_for_extraction(conversation: ParsedConversation, start: int = 0, limit: int | None = None) -> str:
    """Format parsed messages for LLM extraction with [msg:N] annotations.

    Args:
        conversation: Parsed conversation.
        start: Start index in messages list.
        limit: Max messages to include (None = all).

    Returns:
        Formatted string with [msg:N] annotations.
    """
    msgs = conversation.messages[start:]
    if limit is not None:
        msgs = msgs[:limit]

    parts: list[str] = []
    for msg in msgs:
        parts.append(f"[msg:{msg.index}] [{msg.role}]\n{msg.content}")

    return "\n\n".join(parts)


def chunk_conversation(conversation: ParsedConversation, chunk_size: int = MAX_MESSAGES_PER_CHUNK) -> list[list[ParsedMessage]]:
    """Split conversation into chunks for LLM processing.

    Returns list of message lists, each within chunk_size.
    """
    messages = conversation.messages
    if len(messages) <= chunk_size:
        return [list(messages)]

    chunks: list[list[ParsedMessage]] = []
    for i in range(0, len(messages), chunk_size):
        chunks.append(list(messages[i : i + chunk_size]))
    return chunks
