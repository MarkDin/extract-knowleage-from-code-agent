"""Tests for digest module."""

import tempfile
from pathlib import Path

from devknowledge.digest import generate_digest


def test_generate_digest():
    items = [
        {"type": "problem", "content": "login timeout", "context": "auth module", "tags": ["auth"]},
        {"type": "solution", "content": "increase timeout to 30s", "context": "", "tags": []},
        {"type": "learning", "content": "Python 3.12 has new type syntax", "context": "", "tags": ["python"]},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = generate_digest(items, target_date="2025-01-15", output_dir=tmpdir)
        assert Path(path).exists()
        content = Path(path).read_text()
        assert "2025-01-15" in content
        assert "login timeout" in content
        assert "解决的问题" in content  # Chinese label for "problem"


def test_empty_digest():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = generate_digest([], target_date="2025-01-15", output_dir=tmpdir)
        content = Path(path).read_text()
        assert "No knowledge" in content


def test_digest_groups_by_type():
    items = [
        {"type": "problem", "content": "A", "context": "", "tags": []},
        {"type": "problem", "content": "B", "context": "", "tags": []},
        {"type": "solution", "content": "C", "context": "", "tags": []},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = generate_digest(items, output_dir=tmpdir)
        content = Path(path).read_text()
        # Problems section should show count 2
        assert "(2)" in content
