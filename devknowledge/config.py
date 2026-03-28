"""Configuration loading and first-run setup.

Reads ~/.dk/config.yaml. Creates ~/.dk/ and default config on first run.
Validates API key from config's api_key_env field (not hardcoded).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = {
    "llm": {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "temperature": 0.3,
    },
    "sources": [
        {
            "name": "claude-code",
            "paths": ["~/.claude/projects/*/"],
            "enabled": True,
        },
        {
            "name": "codex",
            "paths": ["~/.codex/sessions/*/*/*/"],
            "enabled": True,
        },
    ],
    "digest": {
        "output_dir": "~/.dk/digests",
        "format": "markdown",
    },
}

DK_DIR = Path.home() / ".dk"
CONFIG_PATH = DK_DIR / "config.yaml"
DB_PATH = DK_DIR / "knowledge.db"
DIGESTS_DIR = DK_DIR / "digests"
ERRORS_DIR = DK_DIR / "errors"
EVAL_DIR = DK_DIR / "eval"


@dataclass
class ProviderConfig:
    """A single LLM provider with its own base_url, model, and keys."""
    name: str = ""
    base_url: str | None = None
    model: str = "gpt-4o-mini"
    api_key_env: str | list[str] = ""
    api_keys: list[str] = field(default_factory=list)

    @property
    def resolved_api_keys(self) -> list[str]:
        keys = list(self.api_keys)
        if self.api_key_env:
            env_names = [self.api_key_env] if isinstance(self.api_key_env, str) else self.api_key_env
            keys.extend(v for name in env_names if (v := os.environ.get(name)))
        return keys


@dataclass
class ClientEntry:
    """Resolved entry for a single LLM client."""
    api_key: str
    base_url: str | None
    model: str


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key_env: str | list[str] = "OPENAI_API_KEY"
    api_keys: list[str] = field(default_factory=list)  # Direct key values, no env vars needed
    base_url: str | None = None
    temperature: float = 0.3
    max_retries: int = 2
    providers: list[ProviderConfig] = field(default_factory=list)

    @property
    def resolved_api_keys(self) -> list[str]:
        """Merge direct api_keys + keys from environment variables."""
        keys = list(self.api_keys)
        env_names = [self.api_key_env] if isinstance(self.api_key_env, str) else self.api_key_env
        keys.extend(v for name in env_names if (v := os.environ.get(name)))
        return keys

    @property
    def resolved_clients(self) -> list[ClientEntry]:
        """Resolve all providers into a flat list of ClientEntry.

        Top-level llm fields are treated as the default provider.
        If providers list is configured, each provider contributes its own entries.
        """
        entries: list[ClientEntry] = []

        # Top-level keys as default provider
        for key in self.resolved_api_keys:
            entries.append(ClientEntry(api_key=key, base_url=self.base_url, model=self.model))

        # Additional providers
        for p in self.providers:
            for key in p.resolved_api_keys:
                entries.append(ClientEntry(api_key=key, base_url=p.base_url, model=p.model))

        return entries


@dataclass
class SourceConfig:
    name: str = ""
    paths: list[str] = field(default_factory=list)
    enabled: bool = True


@dataclass
class DigestConfig:
    output_dir: str = "~/.dk/digests"
    format: str = "markdown"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    sources: list[SourceConfig] = field(default_factory=list)
    digest: DigestConfig = field(default_factory=DigestConfig)


def _ensure_list(value: Any) -> list[str]:
    """Ensure a value is a list of strings (handles YAML scalar → list)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return value
    return []


def load_config() -> Config:
    """Load config from ~/.dk/config.yaml, creating defaults if needed."""
    _ensure_dk_dir()

    if not CONFIG_PATH.exists():
        _write_default_config()

    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f) or {}

    llm_raw = raw.get("llm", {})

    providers: list[ProviderConfig] = []
    for p in llm_raw.get("providers", []):
        if not isinstance(p, dict):
            continue
        providers.append(ProviderConfig(
            name=p.get("name", ""),
            base_url=p.get("base_url"),
            model=p.get("model", "gpt-4o-mini"),
            api_key_env=p.get("api_key_env", ""),
            api_keys=_ensure_list(p.get("api_keys", [])),
        ))

    llm = LLMConfig(
        provider=llm_raw.get("provider", "openai"),
        model=llm_raw.get("model", "gpt-4o-mini"),
        api_key_env=llm_raw.get("api_key_env", "OPENAI_API_KEY"),
        api_keys=_ensure_list(llm_raw.get("api_keys", [])),
        base_url=llm_raw.get("base_url"),
        temperature=llm_raw.get("temperature", 0.3),
        providers=providers,
    )

    sources = []
    for s in raw.get("sources", []):
        sources.append(SourceConfig(
            name=s.get("name", ""),
            paths=s.get("paths", []),
            enabled=s.get("enabled", True),
        ))

    digest_raw = raw.get("digest", {})
    digest = DigestConfig(
        output_dir=digest_raw.get("output_dir", "~/.dk/digests"),
        format=digest_raw.get("format", "markdown"),
    )

    return Config(llm=llm, sources=sources, digest=digest)


def validate_api_key(config: Config) -> list[str]:
    """Validate API key is set. Returns list of keys or raises SystemExit."""
    clients = config.llm.resolved_clients
    if not clients:
        print("Error: no API key found. Use one of:")
        print("  api_keys: [sk-...] in ~/.dk/config.yaml")
        print("  or set OPENAI_API_KEY environment variable")
        print("  or configure providers list with per-provider api_keys")
        raise SystemExit(1)
    return [c.api_key for c in clients]


def _ensure_dk_dir() -> None:
    """Create ~/.dk/ and subdirectories if they don't exist."""
    for d in [DK_DIR, DIGESTS_DIR, ERRORS_DIR, EVAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _write_default_config() -> None:
    """Write default config.yaml."""
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False, allow_unicode=True)
