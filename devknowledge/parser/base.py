"""Base parser protocol — extensible interface for conversation parsers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence


@dataclass
class ParsedMessage:
    """A single message in a parsed conversation."""

    index: int          # [msg:N] annotation
    role: str           # "user" | "assistant"
    content: str        # text content (preprocessed, tool payloads removed)
    raw_type: str = ""  # original JSONL top-level type for debugging


@dataclass
class ParsedConversation:
    """A parsed conversation ready for knowledge extraction."""

    file_path: str
    messages: Sequence[ParsedMessage]
    metadata: dict = field(default_factory=dict)  # source-specific metadata


class Parser(Protocol):
    """Protocol for conversation parsers. Each AI tool gets its own implementation."""

    def parse(self, file_path: str) -> ParsedConversation | None:
        """Parse a conversation file. Returns None if file should be skipped."""
        ...

    def should_process(self, file_path: str) -> bool:
        """Check if this file should be processed (format check, skip rules)."""
        ...
