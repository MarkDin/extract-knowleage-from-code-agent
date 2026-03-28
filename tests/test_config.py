"""Tests for config module."""

import os
from pathlib import Path
from unittest import mock

import pytest

from devknowledge.config import Config, LLMConfig, ProviderConfig, load_config, validate_api_key


class TestLLMConfig:
    def test_reads_env_var(self):
        with mock.patch.dict(os.environ, {"MY_API_KEY": "test-key-123"}):
            llm = LLMConfig(model="gpt-4o-mini", api_key_env="MY_API_KEY")
            assert llm.resolved_api_keys == ["test-key-123"]

    def test_default_env_var(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-abc"}):
            llm = LLMConfig()
            assert llm.resolved_api_keys == ["sk-abc"]

    def test_multi_env_vars(self):
        with mock.patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-key1",
            "OPENAI_API_KEY_2": "sk-key2",
            "OPENAI_API_KEY_3": "sk-key3",
        }):
            llm = LLMConfig(api_key_env=["OPENAI_API_KEY", "OPENAI_API_KEY_2", "OPENAI_API_KEY_3"])
            assert llm.resolved_api_keys == ["sk-key1", "sk-key2", "sk-key3"]

    def test_multi_env_vars_partial(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-key1"}, clear=False):
            os.environ.pop("OPENAI_API_KEY_2", None)
            llm = LLMConfig(api_key_env=["OPENAI_API_KEY", "OPENAI_API_KEY_2"])
            assert llm.resolved_api_keys == ["sk-key1"]

    def test_direct_api_keys(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            llm = LLMConfig(api_keys=["sk-direct1", "sk-direct2"])
            assert llm.resolved_api_keys == ["sk-direct1", "sk-direct2"]

    def test_mixed_direct_and_env_keys(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-env1"}):
            llm = LLMConfig(
                api_key_env="OPENAI_API_KEY",
                api_keys=["sk-direct1", "sk-direct2"],
            )
            assert llm.resolved_api_keys == ["sk-direct1", "sk-direct2", "sk-env1"]

    def test_empty_when_nothing_configured(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            llm = LLMConfig()
            assert llm.resolved_api_keys == []


class TestResolvedClients:
    def test_top_level_only(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            llm = LLMConfig(
                api_keys=["sk-a", "sk-b"],
                base_url="https://api.openai.com/v1",
                model="gpt-4o",
            )
            clients = llm.resolved_clients
            assert len(clients) == 2
            assert all(c.base_url == "https://api.openai.com/v1" for c in clients)
            assert all(c.model == "gpt-4o" for c in clients)

    def test_providers_only(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            llm = LLMConfig(
                api_key_env="NONEXISTENT",
                providers=[
                    ProviderConfig(
                        name="zhipu",
                        base_url="https://open.bigmodel.cn/api/paas/v4",
                        model="glm-4",
                        api_keys=["zhipu-key1"],
                    ),
                    ProviderConfig(
                        name="deepseek",
                        base_url="https://api.deepseek.com",
                        model="deepseek-chat",
                        api_keys=["ds-key1", "ds-key2"],
                    ),
                ],
            )
            clients = llm.resolved_clients
            assert len(clients) == 3
            assert clients[0].base_url == "https://open.bigmodel.cn/api/paas/v4"
            assert clients[0].model == "glm-4"
            assert clients[1].base_url == "https://api.deepseek.com"
            assert clients[1].model == "deepseek-chat"
            assert clients[2].base_url == "https://api.deepseek.com"
            assert clients[2].model == "deepseek-chat"

    def test_mixed_top_level_and_providers(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            llm = LLMConfig(
                api_keys=["sk-top"],
                base_url="https://api.openai.com/v1",
                model="gpt-4o-mini",
                providers=[
                    ProviderConfig(
                        name="zhipu",
                        base_url="https://open.bigmodel.cn/api/paas/v4",
                        model="glm-4",
                        api_keys=["zhipu-key1"],
                    ),
                ],
            )
            clients = llm.resolved_clients
            assert len(clients) == 2
            assert clients[0].model == "gpt-4o-mini"
            assert clients[0].base_url == "https://api.openai.com/v1"
            assert clients[1].model == "glm-4"
            assert clients[1].base_url == "https://open.bigmodel.cn/api/paas/v4"

    def test_provider_with_env_keys(self):
        with mock.patch.dict(os.environ, {"ZHIPU_KEY": "zhipu-env-key"}, clear=True):
            llm = LLMConfig(
                api_key_env="NONEXISTENT",
                providers=[
                    ProviderConfig(
                        name="zhipu",
                        base_url="https://open.bigmodel.cn/api/paas/v4",
                        model="glm-4",
                        api_key_env="ZHIPU_KEY",
                    ),
                ],
            )
            clients = llm.resolved_clients
            assert len(clients) == 1
            assert clients[0].api_key == "zhipu-env-key"
            assert clients[0].model == "glm-4"


class TestValidateApiKey:
    def test_returns_key_if_set(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test123"}):
            config = Config(llm=LLMConfig(api_key_env="OPENAI_API_KEY"))
            keys = validate_api_key(config)
            assert keys == ["sk-test123"]

    def test_returns_direct_keys(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            config = Config(llm=LLMConfig(api_keys=["sk-direct1", "sk-direct2"]))
            keys = validate_api_key(config)
            assert keys == ["sk-direct1", "sk-direct2"]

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
