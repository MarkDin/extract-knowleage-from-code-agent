"""Tests for CLI commands via Typer CliRunner."""

from unittest import mock

import pytest
from typer.testing import CliRunner

from devknowledge.cli import app


runner = CliRunner()


class TestScan:
    def test_scan_no_files(self):
        mock_conn = mock.MagicMock()
        with mock.patch("devknowledge.cli._load_config"), \
             mock.patch("devknowledge.cli._get_extractor"), \
             mock.patch("devknowledge.cli.init_db", return_value=mock_conn):
            with mock.patch("devknowledge.cli.scan_sources", return_value=[]):
                result = runner.invoke(app, ["scan"])
                assert "No conversation files found" in result.output

    def test_scan_help(self):
        result = runner.invoke(app, ["scan", "--help"])
        assert result.exit_code == 0
        assert "--since" in result.output
        assert "--retry" in result.output


class TestSearch:
    def test_search_no_results(self):
        with mock.patch("devknowledge.cli.init_db") as mock_db:
            mock_conn = mock.MagicMock()
            mock_db.return_value = mock_conn
            with mock.patch("devknowledge.cli.search_knowledge", return_value=[]):
                result = runner.invoke(app, ["search", "test query"])
                assert "No results found" in result.output

    def test_search_shows_source_location_and_file(self):
        rows = [{
            "type": "solution",
            "content": "Configured Vite proxy",
            "context": "frontend hit CORS",
            "tags": ["vite", "cors"],
            "source_location": {
                "message_range": [1, 3],
                "source_excerpt": "blocked by CORS policy",
            },
            "file_path": "/tmp/session.jsonl",
        }]
        with mock.patch("devknowledge.cli.init_db") as mock_db:
            mock_conn = mock.MagicMock()
            mock_db.return_value = mock_conn
            with mock.patch("devknowledge.cli.search_knowledge", return_value=rows):
                result = runner.invoke(app, ["search", "CORS"])
                assert "blocked by CORS policy" in result.output
                assert "msg 1-3" in result.output
                assert "/tmp/session.jsonl" in result.output

    def test_search_help(self):
        result = runner.invoke(app, ["search", "--help"])
        assert "--limit" in result.output


class TestDigest:
    def test_digest_no_items(self):
        with mock.patch("devknowledge.cli.init_db") as mock_db:
            mock_conn = mock.MagicMock()
            mock_db.return_value = mock_conn
            with mock.patch("devknowledge.cli.get_knowledge_by_date", return_value=[]):
                result = runner.invoke(app, ["digest"])
                assert "No knowledge items" in result.output


class TestToday:
    def test_today_no_items(self):
        with mock.patch("devknowledge.cli.init_db") as mock_db:
            mock_conn = mock.MagicMock()
            mock_db.return_value = mock_conn
            with mock.patch("devknowledge.cli.get_knowledge_by_date", return_value=[]):
                result = runner.invoke(app, ["today"])
                # Exits cleanly with no output
                assert result.exit_code == 0

    def test_today_with_items(self):
        items = [
            {"type": "problem", "content": "test issue", "context": "", "tags": []},
        ]
        with mock.patch("devknowledge.cli.init_db") as mock_db:
            mock_conn = mock.MagicMock()
            mock_db.return_value = mock_conn
            with mock.patch("devknowledge.cli.get_knowledge_by_date", return_value=items):
                result = runner.invoke(app, ["today"])
                assert "test issue" in result.output


class TestStatus:
    def test_status_shows_info(self):
        mock_status = {
            "total_conversations": 5,
            "knowledge_items": 10,
            "failed": 0,
            "recent_failures": [],
        }
        with mock.patch("devknowledge.cli.init_db") as mock_db:
            mock_conn = mock.MagicMock()
            mock_db.return_value = mock_conn
            with mock.patch("devknowledge.cli.get_status", return_value=mock_status):
                result = runner.invoke(app, ["status"])
                assert "5" in result.output
                assert "10" in result.output


class TestInit:
    def test_init_install(self):
        with mock.patch("devknowledge.cli.init_shell", return_value="Added to .zshrc"):
            result = runner.invoke(app, ["init"])
            assert "Added to .zshrc" in result.output

    def test_init_uninstall(self):
        with mock.patch("devknowledge.cli.uninstall_shell", return_value="Removed from .zshrc"):
            result = runner.invoke(app, ["init", "--uninstall"])
            assert "Removed" in result.output

    def test_init_notify(self):
        with mock.patch("devknowledge.cli.init_notify", return_value="Installed daily scan"):
            result = runner.invoke(app, ["init", "--notify"])
            assert "Installed daily scan" in result.output


class TestEvalRun:
    def test_eval_help(self):
        result = runner.invoke(app, ["eval", "run", "--help"])
        assert result.exit_code == 0
        assert "--dataset" in result.output
