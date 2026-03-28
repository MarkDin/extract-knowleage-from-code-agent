"""Configuration loading and first-run setup.

Reads ~/.dk/config.yaml. Creates ~/.dk/ and default config on first run.
Validates API key from config's api_key_env field (not hardcoded).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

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
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None
    temperature: float = 0.3
    max_retries: int = 2

    @property
    def api_key(self) -> str | None:
        """Read API key from the environment variable named in config."""
        return os.environ.get(self.api_key_env)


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


def load_config() -> Config:
    """Load config from ~/.dk/config.yaml, creating defaults if needed."""
    _ensure_dk_dir()

    if not CONFIG_PATH.exists():
        _write_default_config()

    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f) or {}

    llm_raw = raw.get("llm", {})
    llm = LLMConfig(
        provider=llm_raw.get("provider", "openai"),
        model=llm_raw.get("model", "gpt-4o-mini"),
        api_key_env=llm_raw.get("api_key_env", "OPENAI_API_KEY"),
        base_url=llm_raw.get("base_url"),
        temperature=llm_raw.get("temperature", 0.3),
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


def validate_api_key(config: Config) -> str:
    """Validate API key is set. Returns the key or raises SystemExit."""
    key = config.llm.api_key
    if not key:
        env_name = config.llm.api_key_env
        print(f"Error: {env_name} environment variable not set.")
        print(f"  export {env_name}=sk-...")
        raise SystemExit(1)
    return key


def _ensure_dk_dir() -> None:
    """Create ~/.dk/ and subdirectories if they don't exist."""
    for d in [DK_DIR, DIGESTS_DIR, ERRORS_DIR, EVAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _write_default_config() -> None:
    """Write default config.yaml."""
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False, allow_unicode=True)
