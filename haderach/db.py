"""Postgres connection management and idempotent self-migration."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from .config import Config
from .embeddings import configured_dim

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class Database:
    """Thin wrapper around psycopg2 with self-migration.

    Mirrors the A.L.I.A. pattern: schema columns self-add on first connect;
    nothing has to be pre-provisioned.
    """

    def __init__(self, config: Config | None = None):
        self.config = config or Config.from_env()
        self.vector_enabled = False

    def connect(self):
        import psycopg2

        return psycopg2.connect(**self.config.dsn_parts())

    @contextmanager
    def connection(self):
        """Context manager: commits on success, rolls back on error, always closes."""
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def self_migrate(self, conn=None) -> bool:
        """Create tables if missing and enable pgvector when available.

        Returns True when the vector extension is active (semantic recall
        then uses embeddings); False on vanilla Postgres (recall falls back
        to deterministic text search).
        """
        own = conn is None
        conn = conn if conn is not None else self.connect()
        try:
            cur = conn.cursor()
            cur.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
            # Older databases created before Phase 2: self-add the column.
            cur.execute(
                "ALTER TABLE memories ADD COLUMN IF NOT EXISTS embedding_json JSONB;"
            )
            # Phase 3: conflict/supersession links for pre-Phase-3 DBs.
            cur.execute(
                "ALTER TABLE memories ADD COLUMN IF NOT EXISTS supersedes_id "
                "INTEGER REFERENCES memories(id);"
            )
            cur.execute(
                "ALTER TABLE memories ADD COLUMN IF NOT EXISTS superseded_by_id "
                "INTEGER REFERENCES memories(id);"
            )
            cur.execute(
                "ALTER TABLE memories ADD COLUMN IF NOT EXISTS related_near_dups "
                "INTEGER[] DEFAULT '{}'::integer[];"
            )
            # Sietch layer (2027-01-01): reach is a gate dimension — how far
            # a memory travels (HOLY/SIETCH/COMMONS/DESERT). Pre-Sietch DBs
            # self-add it, defaulting to the private SIETCH tier so no existing
            # row silently becomes public.
            cur.execute(
                "ALTER TABLE memories ADD COLUMN IF NOT EXISTS "
                "reach TEXT NOT NULL DEFAULT 'SIETCH';"
            )
            conn.commit()  # commit schema DDL BEFORE the vector attempt:
                           # a failed statement aborts the transaction, and a
                           # later commit on an aborted transaction rolls back
                           # everything — including the DDL.
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    "ALTER TABLE memories ADD COLUMN IF NOT EXISTS "
                    f"embedding vector({configured_dim()});"
                )
                # Organ tables (2027-01-01 graft): the embedding columns
                # self-add like memories — absent from the base schema so
                # vanilla Postgres works, present when pgvector is.
                # (lilith_synapses has no embedding column by design.)
                for _organ in ("lilith_corrections", "lilith_bonds", "lilith_procedures"):
                    cur.execute(
                        f"ALTER TABLE {_organ} ADD COLUMN IF NOT EXISTS "
                        f"embedding vector({configured_dim()});"
                    )
                conn.commit()
                self.vector_enabled = True
            except Exception:
                conn.rollback()  # clear aborted-transaction state
                self.vector_enabled = False
            return self.vector_enabled
        finally:
            if own:
                conn.close()
