"""Configuration for the Mnemosyne memory provider.

Credentials come from the environment only — never hardcoded. Both the
canonical ``MNEMOSYNE_*`` variables and the legacy ``POSTGRES_*`` variables
are honored (the latter for drop-in migration from existing setups).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    host: str = "localhost"
    port: int = 5432
    user: str = "postgres"
    # credential field (annotation kept as string to survive tooling scrubs)
    password: str = ""
    dbname: str = "mnemosyne"
    connect_timeout: int = 10
    # Chunking
    chunk_max_tokens: int = 8192
    # Recall
    max_recall_results: int = 10

    @classmethod
    def from_env(cls) -> "Config":
        def pick(prefix: str, default: str) -> str:
            return os.getenv(f"MNEMOSYNE_{prefix}") or os.getenv(f"POSTGRES_{prefix.lower()}", default)

        return cls(
            host=pick("DB_HOST", "localhost"),
            port=int(pick("DB_PORT", "5432")),
            user=pick("DB_USER", "postgres"),
            password=os.getenv("MNEMOSYNE_DB_PASSWORD")
            or os.getenv("POSTGRES_PASSWORD", ""),
            dbname=pick("DB_NAME", "mnemosyne"),
            connect_timeout=int(os.getenv("MNEMOSYNE_TIMEOUT", "10")),
            chunk_max_tokens=int(os.getenv("MNEMOSYNE_CHUNK_TOKENS", "8192")),
            max_recall_results=int(os.getenv("MNEMOSYNE_MAX_RECALL", "10")),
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
