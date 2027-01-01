"""Configuration for the Haderach memory provider.

Credentials come from the environment only — never hardcoded. Resolution
precedence, highest to lowest:

1. Process environment — ``HADERACH_*`` (canonical) then legacy ``POSTGRES_*``.
2. A profile ``.env`` file — discovered from ``HERMES_HOME/.env`` then
   ``./.env`` — so a deployment can keep credentials in the profile instead of
   exporting them into every process (Lilith's ask #4a).
3. Built-in defaults.

Both the canonical ``HADERACH_*`` variables and the legacy ``POSTGRES_*``
variables are honored (the latter for drop-in migration from existing setups).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# Cache of parsed .env files, keyed by resolved path, so repeated
# Config.from_env() calls (e.g. is_available() + initialize()) parse once.
_DOTENV_CACHE: Dict[str, Dict[str, str]] = {}


def _parse_dotenv(path: Path) -> Dict[str, str]:
    """Parse a simple KEY=VALUE .env file.

    Dependency-free on purpose: the provider must not require python-dotenv
    just to read its own credentials. Ignores blank lines and ``#`` comments;
    strips one pair of surrounding single or double quotes from the value.
    A malformed file degrades to whatever it managed to parse (fail-open).
    """
    out: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


def _dotenv_values() -> Dict[str, str]:
    """Discover and return a profile .env file's values (empty if none).

    Order: ``$HERMES_HOME/.env`` first (the profile home Hermes sets), then
    the current working directory. First hit wins; result is cached by path.
    """
    candidates: list = []
    home = os.getenv("HERMES_HOME")
    if home:
        candidates.append(Path(home) / ".env")
    candidates.append(Path.cwd() / ".env")
    for cand in candidates:
        try:
            if cand.is_file():
                key = str(cand)
                if key not in _DOTENV_CACHE:
                    _DOTENV_CACHE[key] = _parse_dotenv(cand)
                return _DOTENV_CACHE[key]
        except Exception:
            continue
    return {}


def clear_dotenv_cache() -> None:
    """Test hook: drop the parsed-.env cache so a new file is re-read."""
    _DOTENV_CACHE.clear()


@dataclass(frozen=True)
class Config:
    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    # credential field (annotation kept as string to survive tooling scrubs)
    password: str = ""
    dbname: str = "haderach"
    connect_timeout: int = 10
    # Chunking
    chunk_max_tokens: int = 8192
    # Recall
    max_recall_results: int = 10

    @classmethod
    def from_env(cls, dotenv: Optional[Dict[str, str]] = None) -> "Config":
        """Build a Config from process env, then a .env file, then defaults.

        ``dotenv`` may be injected (tests); when omitted it is auto-discovered
        from ``HERMES_HOME/.env`` / ``./.env``. Precedence is always
        process-env > dotenv > default for every field.
        """
        env = os.environ
        dot = _dotenv_values() if dotenv is None else dotenv

        def pick(prefix: str, default: str) -> str:
            return (
                env.get(f"HADERACH_{prefix}")
                or env.get(f"POSTGRES_{prefix.lower()}")
                or dot.get(f"HADERACH_{prefix}")
                or dot.get(f"POSTGRES_{prefix.lower()}")
                or default
            )

        pw = (
            env.get("HADERACH_DB_PASSWORD")
            or env.get("POSTGRES_PASSWORD")
            or dot.get("HADERACH_DB_PASSWORD")
            or dot.get("POSTGRES_PASSWORD")
            or ""
        )

        return cls(
            host=pick("DB_HOST", "localhost"),
            port=int(pick("DB_PORT", "5432")),
            user=pick("DB_USER", "postgres"),
            password=pw,
            dbname=pick("DB_NAME", "haderach"),
            connect_timeout=int(
                env.get("HADERACH_TIMEOUT") or dot.get("HADERACH_TIMEOUT") or "10"
            ),
            chunk_max_tokens=int(
                env.get("HADERACH_CHUNK_TOKENS")
                or dot.get("HADERACH_CHUNK_TOKENS")
                or "8192"
            ),
            max_recall_results=int(
                env.get("HADERACH_MAX_RECALL")
                or dot.get("HADERACH_MAX_RECALL")
                or "10"
            ),
        )

    def dsn_parts(self) -> dict:
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "dbname": self.dbname,
            "connect_timeout": self.connect_timeout,
        }
