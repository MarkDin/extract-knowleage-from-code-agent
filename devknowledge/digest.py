"""Daily digest generator — Markdown summary grouped by knowledge type."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .config import DIGESTS_DIR


TYPE_LABELS = {
    "problem": "解决的问题",
    "solution": "找到的解决方案",
    "decision": "做出的技术决策",
    "command": "命令速查",
    "learning": "学到的新知识",
}

TYPE_ORDER = ["problem", "solution", "decision", "command", "learning"]


def generate_digest(
    knowledge_items: list[dict],
    target_date: str | None = None,
    output_dir: str | None = None,
) -> str:
    """Generate a Markdown digest from knowledge items.

    Args:
        knowledge_items: List of knowledge item dicts from storage.
        target_date: Date string (YYYY-MM-DD). Defaults to today.
        output_dir: Output directory. Defaults to config digest dir.

    Returns:
        Path to the generated digest file.
    """
    if target_date is None:
        target_date = str(date.today())

    # Group by type
    grouped: dict[str, list[dict]] = {}
    for item in knowledge_items:
        t = item.get("type", "learning")
        grouped.setdefault(t, []).append(item)

    # Build Markdown
    lines = [f"# DevKnowledge Digest — {target_date}", ""]

    for knowledge_type in TYPE_ORDER:
        items = grouped.get(knowledge_type, [])
        if not items:
            continue

        label = TYPE_LABELS.get(knowledge_type, knowledge_type)
        lines.append(f"## {label} ({len(items)})")

        for item in items:
            content = item.get("content", "")
            context = item.get("context", "")
            tags = item.get("tags", [])

            line = f"- **{content[:80]}**"
            if context:
                line += f": {context[:120]}"
            if tags:
                line += f" `{' '.join(tags[:5])}`"
            lines.append(line)

        lines.append("")

    if not grouped:
        lines.append("*No knowledge extracted for this date.*")
        lines.append("")

    markdown = "\n".join(lines)

    # Write to file
    out_dir = Path(output_dir) if output_dir else DIGESTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{target_date}.md"
    out_path.write_text(markdown, encoding="utf-8")

    return str(out_path)
