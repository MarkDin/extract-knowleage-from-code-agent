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
            assert llm.api_keys == ["test-key-123"]

    def test_default_env_var(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-abc"}):
            llm = LLMConfig()
            assert llm.api_keys == ["sk-abc"]

    def test_multi_env_vars(self):
        with mock.patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-key1",
            "OPENAI_API_KEY_2": "sk-key2",
            "OPENAI_API_KEY_3": "sk-key3",
        }):
            llm = LLMConfig(api_key_env=["OPENAI_API_KEY", "OPENAI_API_KEY_2", "OPENAI_API_KEY_3"])
            assert llm.api_keys == ["sk-key1", "sk-key2", "sk-key3"]

    def test_multi_env_vars_partial(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-key1"}, clear=False):
            os.environ.pop("OPENAI_API_KEY_2", None)
            llm = LLMConfig(api_key_env=["OPENAI_API_KEY", "OPENAI_API_KEY_2"])
            assert llm.api_keys == ["sk-key1"]

    def test_multi_env_vars_none_set(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            llm = LLMConfig(api_key_env=["OPENAI_API_KEY", "OPENAI_API_KEY_2"])
            assert llm.api_keys == []


class TestValidateApiKey:
    def test_returns_key_if_set(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test123"}):
            config = Config(llm=LLMConfig(api_key_env="OPENAI_API_KEY"))
            keys = validate_api_key(config)
            assert keys == ["sk-test123"]

    def test_returns_multiple_keys(self):
        with mock.patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-key1",
            "OPENAI_API_KEY_2": "sk-key2",
        }):
            config = Config(llm=LLMConfig(api_key_env=["OPENAI_API_KEY", "OPENAI_API_KEY_2"]))
            keys = validate_api_key(config)
            assert keys == ["sk-key1", "sk-key2"]

    def test_exits_if_missing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            os.environ.pop("OPENAI_API_KEY", None)
            config = Config(llm=LLMConfig(api_key_env="OPENAI_API_KEY"))
            with pytest.raises(SystemExit):
                validate_api_key(config)
