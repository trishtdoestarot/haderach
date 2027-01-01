"""Unit tests for haderach.config — env/.env resolution + precedence.

Covers Lilith's ask #4a: credentials may come from a profile ``.env`` file
(not only the process environment), with process-env > .env > defaults.
Pure logic, no DB, no network.
"""
import os

import pytest

from haderach import config as C
from haderach.config import Config, _parse_dotenv


# --------------------------------------------------------------- defaults
def test_defaults_when_nothing_set(monkeypatch):
    for k in (
        "HADERACH_DB_HOST", "HADERACH_DB_PORT", "HADERACH_DB_USER",
        "HADERACH_DB_PASSWORD", "HADERACH_DB_NAME",
        "POSTGRES_db_host", "POSTGRES_db_port", "POSTGRES_db_user",
        "POSTGRES_db_name", "POSTGRES_PASSWORD",
    ):
        monkeypatch.delenv(k, raising=False)
    C.clear_dotenv_cache()
    cfg = Config.from_env(dotenv={})
    assert cfg.host == "localhost"
    assert cfg.port == 5432
    assert cfg.user == "postgres"
    assert cfg.password == ""
    assert cfg.dbname == "haderach"


# ------------------------------------------------- process env resolution
def test_process_env_canonical(monkeypatch):
    monkeypatch.setenv("HADERACH_DB_HOST", "spark.local")
    monkeypatch.setenv("HADERACH_DB_PORT", "6432")
    monkeypatch.setenv("HADERACH_DB_NAME", "lilith")
    cfg = Config.from_env(dotenv={})
    assert cfg.host == "spark.local"
    assert cfg.port == 6432
    assert cfg.dbname == "lilith"


def test_process_env_legacy_postgres(monkeypatch):
    # Original convention: legacy keys are POSTGRES_<lowercased prefix>,
    # i.e. POSTGRES_db_host / POSTGRES_db_name (preserved from pre-#4a code).
    for k in ("HADERACH_DB_HOST", "HADERACH_DB_NAME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("POSTGRES_db_host", "legacy.host")
    monkeypatch.setenv("POSTGRES_db_name", "legacydb")
    cfg = Config.from_env(dotenv={})
    assert cfg.host == "legacy.host"
    assert cfg.dbname == "legacydb"


# ---------------------------------------------------- dotenv (ask #4a)
def test_dotenv_used_when_process_env_absent(monkeypatch):
    # The full credential set — NAME was missing from this list, so a shell
    # env carrying HADERACH_DB_NAME (the gateway's does) leaked past the
    # "process env absent" premise and broke the pin (2027-01-01).
    for k in ("HADERACH_DB_HOST", "POSTGRES_HOST", "HADERACH_DB_PASSWORD",
              "POSTGRES_PASSWORD", "HADERACH_DB_USER", "POSTGRES_USER",
              "HADERACH_DB_NAME", "POSTGRES_DB"):
        monkeypatch.delenv(k, raising=False)
    dot = {
        "HADERACH_DB_HOST": "dotenv.host",
        "HADERACH_DB_USER": "dotenv_user",
        "HADERACH_DB_PASSWORD": "dotenv_pw",
        "HADERACH_DB_NAME": "dotenv_db",
    }
    cfg = Config.from_env(dotenv=dot)
    assert cfg.host == "dotenv.host"
    assert cfg.user == "dotenv_user"
    assert cfg.password == "dotenv_pw"
    assert cfg.dbname == "dotenv_db"


def test_process_env_beats_dotenv(monkeypatch):
    monkeypatch.setenv("HADERACH_DB_HOST", "process.wins")
    dot = {"HADERACH_DB_HOST": "dotenv.loses"}
    cfg = Config.from_env(dotenv=dot)
    assert cfg.host == "process.wins"


def test_dotenv_legacy_postgres_keys(monkeypatch):
    for k in ("HADERACH_DB_HOST", "POSTGRES_db_host"):
        monkeypatch.delenv(k, raising=False)
    # Only legacy POSTGRES_* present in the .env file.
    cfg = Config.from_env(dotenv={"POSTGRES_db_host": "legacy.dotenv"})
    assert cfg.host == "legacy.dotenv"


# --------------------------------------------------------- .env parsing
def test_parse_dotenv_quotes_comments_blank(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "# a comment\n"
        "\n"
        "HADERACH_DB_HOST=plain\n"
        'HADERACH_DB_PASSWORD="quoted pw"\n'
        "HADERACH_DB_USER='single'\n"
        "   HADERACH_DB_NAME = spaced \n"
        "NOEQUALS\n"
        "=nokey\n",
        encoding="utf-8",
    )
    parsed = _parse_dotenv(p)
    assert parsed["HADERACH_DB_HOST"] == "plain"
    assert parsed["HADERACH_DB_PASSWORD"] == "quoted pw"
    assert parsed["HADERACH_DB_USER"] == "single"
    assert parsed["HADERACH_DB_NAME"] == "spaced"
    assert "NOEQUALS" not in parsed
    assert "" not in parsed


def test_parse_dotenv_missing_file_is_empty(tmp_path):
    assert _parse_dotenv(tmp_path / "does_not_exist") == {}


# ------------------------------------------- HERMES_HOME discovery
def test_hermes_home_env_file_discovered(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("HADERACH_DB_HOST=hermes_home.host\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for k in ("HADERACH_DB_HOST", "POSTGRES_db_host"):
        monkeypatch.delenv(k, raising=False)
    C.clear_dotenv_cache()
    cfg = Config.from_env()  # no injected dict -> auto-discover
    assert cfg.host == "hermes_home.host"
    C.clear_dotenv_cache()


def test_dsn_parts_shape():
    cfg = Config.from_env(dotenv={})
    parts = cfg.dsn_parts()
    assert set(parts) == {
        "host", "port", "user", "password", "dbname", "connect_timeout",
    }


# ---------------------------------------------------------------------------
# Lilith ask #4b — diagnose() surfaces the specific unavailability reason
# (beyond the once-per-process warn key)
# ---------------------------------------------------------------------------

def test_diagnose_import_stage(monkeypatch):
    # Simulate psycopg2 missing: sys.modules value None forces ImportError.
    import sys
    monkeypatch.setitem(sys.modules, "psycopg2", None)
    from haderach.provider import HaderachProvider
    p = HaderachProvider()
    d = p.diagnose()
    assert d["available"] is False
    assert d["stage"] == "import"
    assert "psycopg2" in d["reason"]
    assert p.is_available() is False


def test_diagnose_connect_stage(monkeypatch):
    import importlib.util
    if importlib.util.find_spec("psycopg2") is None:
        pytest.skip("psycopg2 not installed in this venv")
    # Point the DB at a closed port (127.0.0.1:1) -> connection refused, so
    # the failure is at the connect stage (driver itself is importable).
    from haderach.config import Config
    from haderach.db import Database
    from haderach.provider import HaderachProvider
    p = HaderachProvider()
    p._db = Database(Config(host="127.0.0.1", port=1, connect_timeout=1))
    d = p.diagnose()
    assert d["available"] is False
    assert d["stage"] == "connect"
    assert d["reason"]  # non-empty, actionable
    assert p.is_available() is False
