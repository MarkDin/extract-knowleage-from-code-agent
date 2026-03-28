"""Tests for config module."""

import os
from pathlib import Path
from unittest import mock

import pytest

from devknowledge.config import Config, LLMConfig, load_config, validate_api_key


class TestLLMConfig:
    def test_reads_env_var(self):
        with mock.patch.dict(os.environ, {"MY_API_KEY": "test-key-123"}):
            llm = LLMConfig(model="gpt-4o-mini", api_key_env="MY_API_KEY")
            assert llm.api_key == "test-key-123"

    def test_default_env_var(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-abc"}):
            llm = LLMConfig()
            assert llm.api_key == "sk-abc"


class TestValidateApiKey:
    def test_returns_key_if_set(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test123"}):
            config = Config(llm=LLMConfig(api_key_env="OPENAI_API_KEY"))
            key = validate_api_key(config)
            assert key == "sk-test123"

    def test_exits_if_missing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            os.environ.pop("OPENAI_API_KEY", None)
            config = Config(llm=LLMConfig(api_key_env="OPENAI_API_KEY"))
            with pytest.raises(SystemExit):
                validate_api_key(config)
