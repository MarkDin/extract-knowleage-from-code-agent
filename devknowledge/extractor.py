"""LLM knowledge extractor — OpenAI-compatible JSON object outputs.

Key decisions:
  - Use response_format={"type": "json_object"} for extraction
  - Separate calls: summary uses full conversation, extraction uses chunks
  - Retry 2x with exponential backoff on failure
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from .config import ClientEntry
from .parser.base import ParsedConversation

logger = logging.getLogger(__name__)

# --- Pydantic models for Structured Outputs ---


class SourceLocation(BaseModel):
    message_range: list[int] = Field(description="Start and end message indices")
    source_excerpt: str = Field(description="Key quote from original conversation (max 200 chars)")


class KnowledgeItem(BaseModel):
    type: str = Field(description="problem | solution | decision | command | learning")
    content: str = Field(description="Concise description (1-2 sentences)")
    context: str = Field(default="", description="Context summary (2-3 sentences, max 500 chars)")
    tags: list[str] = Field(default_factory=list, description="Relevant tech/concept tags")
    source_location: SourceLocation | None = Field(default=None, description="Source reference")


class ExtractionResult(BaseModel):
    items: list[KnowledgeItem] = Field(default_factory=list, description="Extracted knowledge items")


VALID_TYPES = {"problem", "solution", "decision", "command", "learning"}

EXTRACTION_SYSTEM_PROMPT = """分析这段编程对话，提取结构化知识。
保留对话的原始语言 (中文/英文)，不要翻译。

关注: 遇到的问题、找到的解决方案、做出的决策、发现的命令/模式、以及关键学习。

对话中每条消息前标有 [msg:N] 编号。

对每条知识:
- type: problem | solution | decision | command | learning
- content: 简洁描述 (1-2 句话)
- context: 相关的上下文摘要 (2-3 句话，最多 500 字符)
- tags: 相关技术/概念标签 (自由标签，不要规范化)
- source_location: {"message_range": [起始消息编号, 结束消息编号], "source_excerpt": "原始对话中最关键的一句话引用 (最多 200 字符)"}

如果没有值得提取的知识，返回空 items 数组。"""

SUMMARY_SYSTEM_PROMPT = """用2-3句话总结这段编程对话的主要内容。
保留对话的原始语言。
关注: 用户想要做什么、遇到了什么问题、最终结果如何。"""


def _normalize_source_location(raw: Any) -> dict[str, Any] | None:
    """Normalize source_location into a predictable dict shape."""
    if not isinstance(raw, dict):
        return None

    message_range = raw.get("message_range")
    if not isinstance(message_range, list):
        message_range = []

    normalized_range: list[int] = []
    for value in message_range[:2]:
        try:
            normalized_range.append(int(value))
        except (TypeError, ValueError):
            continue

    source_excerpt = raw.get("source_excerpt")
    if not isinstance(source_excerpt, str):
        source_excerpt = ""

    return {
        "message_range": normalized_range,
        "source_excerpt": source_excerpt,
    }


def normalize_items_raw(parsed: Any) -> list[dict[str, Any]] | None:
    """Normalize model JSON into a list of item dicts."""
    if isinstance(parsed, dict):
        if "items" not in parsed:
            return None
        items_raw = parsed.get("items", [])
    elif isinstance(parsed, list):
        items_raw = parsed
    else:
        return None

    if not isinstance(items_raw, list):
        return None

    normalized: list[dict[str, Any]] = []
    for item_dict in items_raw:
        if not isinstance(item_dict, dict):
            continue

        tags = item_dict.get("tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        elif isinstance(tags, list):
            tags = [str(t).strip() for t in tags if str(t).strip()]
        else:
            tags = []

        item_dict["tags"] = tags

        source_location = _normalize_source_location(item_dict.get("source_location"))
        if source_location is not None:
            item_dict["source_location"] = source_location
        elif "source_location" in item_dict:
            item_dict["source_location"] = None

        normalized.append(item_dict)

    return normalized


class _PoolEntry:
    """A single client with its associated model."""
    __slots__ = ("client", "model")

    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.model = model


class KeyPool:
    """Round-robin pool of OpenAI clients with 429 rotation."""

    def __init__(self, entries: list[_PoolEntry]):
        self.entries = entries
        self._index = 0
        self._lock = threading.Lock()

    @classmethod
    def from_keys(cls, api_keys: list[str], base_url: str | None = None, model: str = "gpt-4o-mini") -> KeyPool:
        """Create pool from a flat list of keys sharing same base_url/model."""
        entries = [
            _PoolEntry(OpenAI(api_key=k, base_url=base_url), model)
            for k in api_keys
        ]
        return cls(entries)

    @classmethod
    def from_clients(cls, client_entries: list[ClientEntry]) -> KeyPool:
        """Create pool from resolved ClientEntry list (multi-provider)."""
        entries = [
            _PoolEntry(OpenAI(api_key=c.api_key, base_url=c.base_url), c.model)
            for c in client_entries
        ]
        return cls(entries)

    def next(self) -> _PoolEntry:
        with self._lock:
            entry = self.entries[self._index]
            self._index = (self._index + 1) % len(self.entries)
            return entry

    def __len__(self) -> int:
        return len(self.entries)


class Extractor:
    """LLM-based knowledge extractor with multi-provider support."""

    def __init__(
        self,
        api_keys: list[str] | str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        temperature: float = 0.3,
        max_retries: int = 2,
        client_entries: list[ClientEntry] | None = None,
    ):
        if client_entries:
            self.pool = KeyPool.from_clients(client_entries)
        else:
            if isinstance(api_keys, str):
                api_keys = [api_keys]
            self.pool = KeyPool.from_keys(api_keys or [], base_url=base_url, model=model)
        self.model = model  # fallback model
        self.temperature = temperature
        self.max_retries = max_retries

    def _next_entry(self) -> _PoolEntry:
        """Get next pool entry (client + model) via round-robin."""
        return self.pool.next()

    def extract_knowledge(self, conversation_text: str) -> list[KnowledgeItem]:
        """Extract knowledge from conversation text (may be a chunk).

        Uses response_format=json_object for more stable OpenAI-compatible parsing.
        """
        return self._call_with_retry(
            lambda: self._extract_call(conversation_text),
        )

    def extract_summary(self, full_conversation_text: str) -> str:
        """Extract a 2-3 sentence summary of the full conversation.

        Separate call from extraction — uses full conversation, not chunks.
        """
        return self._call_with_retry(
            lambda: self._summary_call(full_conversation_text),
        )

    def _extract_call(self, text: str) -> list[KnowledgeItem]:
        """Single extraction call."""
        prompt = (
            EXTRACTION_SYSTEM_PROMPT
            + "\n\n输出必须为一个 JSON 对象，且只能包含顶层字段 items。"
            + "\nitems 必须是数组，不要输出 markdown 代码块。"
        )

        entry = self._next_entry()
        response = entry.client.chat.completions.create(
            model=entry.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"对话内容:\n{text}"},
            ],
        )

        content = response.choices[0].message.content
        if not content:
            return []

        # Strip markdown code block if present
        content = content.strip()
        if content.startswith("```"):
            # Remove ```json or ``` at start and ``` at end
            lines = content.split("\n")
            lines = lines[1:]  # skip opening ```
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        # Parse JSON — prefer {"items":[...]} but keep list fallback for compatibility
        parsed = json.loads(content)
        items_raw = normalize_items_raw(parsed)
        if items_raw is None:
            logger.warning("Unexpected extraction payload shape: %s", type(parsed))
            return []

        result = ExtractionResult(items=items_raw)

        # Validate types
        return [item for item in result.items if item.type in VALID_TYPES and item.content.strip()]

    def _summary_call(self, text: str) -> str:
        """Single summary call."""
        entry = self._next_entry()
        response = entry.client.chat.completions.create(
            model=entry.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": f"对话内容:\n{text}"},
            ],
        )

        return response.choices[0].message.content or ""

    def _call_with_retry(self, fn: Any) -> Any:
        """Call fn with exponential backoff retry. Rotates provider on 429/5xx."""
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                should_rotate = (
                    "429" in str(e)
                    or "rate" in err_str
                    or "500" in str(e)
                    or "502" in str(e)
                    or "503" in str(e)
                    or "internal server error" in err_str
                )
                if attempt < self.max_retries:
                    if should_rotate and len(self.pool) > 1:
                        logger.warning("Provider error, rotating to next (attempt %d/%d): %s",
                                       attempt + 1, self.max_retries + 1, type(e).__name__)
                    else:
                        wait = 2 ** attempt
                        logger.warning("LLM call failed (attempt %d/%d): %s. Retrying in %ds...",
                                       attempt + 1, self.max_retries + 1, e, wait)
                        time.sleep(wait)
                else:
                    logger.error("LLM call failed after %d attempts: %s", self.max_retries + 1, e)
        raise last_error
