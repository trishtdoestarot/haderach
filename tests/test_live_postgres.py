"""Live round-trip against a REAL Postgres (CI service or local DB).

Unlike the hermetic unit suite (which uses fake cursors), this exercises the
actual DB-backed path: connection, schema self-migration, provenance-gated
write, recall round-trip, and state reporting — against a real database.

It SKIPS automatically when no Postgres is reachable, so the hermetic suite
stays green on machines without a database. In CI the workflow starts a
``postgres`` service and sets ``HADERACH_DB_*``; the tests then run for real.

The core CI image has no pgvector/fastembed, so recall degrades to
deterministic text search (ILIKE on topic+content) — exactly the guaranteed
fallback path this suite is meant to prove. The pgvector/vector path degrades
in and is covered separately.
"""
from __future__ import annotations

import pytest

from haderach import HaderachProvider

# A distinctive, collision-free token so recall can find the row by content.
CANARY = "haderach-ci-canary-7f3a9c"


def _db_reachable() -> bool:
    try:
        return HaderachProvider().is_available()
    except Exception:
        return False


@pytest.fixture
def live():
    if not _db_reachable():
        pytest.skip("no reachable Postgres (set HADERACH_DB_HOST/PORT/USER/NAME)")
    p = HaderachProvider()
    p.initialize("ci-live-session")
    yield p
    try:
        p.shutdown()
    except Exception:
        pass


def test_live_remember_writes_and_returns_id(live):
    out = live.handle_tool_call(
        "haderach_remember",
        {
            "topic": "CI canary probe",
            "content": f"unique canary {CANARY} written against real Postgres",
            "source": "test",
            "status": "confirmed",
        },
    )
    assert "Remembered (id" in out, f"unexpected remember output: {out!r}"
    assert "requires" not in out.lower()


def test_live_recall_roundtrip_finds_content(live):
    live.handle_tool_call(
        "haderach_remember",
        {
            "topic": "CI recall target",
            "content": f"locate this row by its canary {CANARY}",
            "source": "test",
            "status": "confirmed",
        },
    )
    rec = live.handle_tool_call("haderach_recall", {"query": CANARY, "limit": 5})
    assert "--- MEMORIES" in rec, f"recall returned no memories: {rec!r}"
    assert CANARY in rec, f"canary content was not recalled: {rec!r}"


def test_live_state_reports_counts_and_integrity(live):
    st = live.handle_tool_call("haderach_state", {})
    assert "HADERACH STATE" in st, f"unexpected state output: {st!r}"
    assert "memories:" in st
    assert "integrity:" in st
