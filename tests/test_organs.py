"""Tests for the organ tables: corrections, bonds, synapses, procedures.

Hermetic (fake cursor): pins the SQL contract — upsert shapes, clamps,
param order, fail-open sentinels. Live (real Postgres, skips when none is
reachable): full tool round-trips through HaderachProvider.handle_tool_call
against the real organ tables.
"""
from __future__ import annotations

import pytest

from haderach import HaderachProvider
from haderach import organs as ORG


# ---------------------------------------------------------------------------
# Fake cursor / conn (same minimal pattern as test_associations)
# ---------------------------------------------------------------------------

class _FakeCur:
    """Minimal cursor: records executes, serves canned rows, optional error."""

    def __init__(self, rows=None, error=None):
        self._rows = rows or []
        self._error = error
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        if self._error is not None:
            raise self._error

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConn:
    def __init__(self, cur):
        self._cur = cur

    def cursor(self):
        return self._cur


def _conn(rows=None, error=None):
    return _FakeConn(_FakeCur(rows=rows, error=error))


# ---------------------------------------------------------------------------
# Corrections
# ---------------------------------------------------------------------------

def test_write_correction_seals_record():
    c = _conn()
    assert ORG.write_correction(c, "old claim", "new truth", "ctx", "TRICIA") is True
    sql, params = c._cur.executed[0]
    assert "INSERT INTO lilith_corrections" in sql
    assert params == ("old claim", "new truth", "ctx", "TRICIA")


def test_write_correction_defaults():
    c = _conn()
    ORG.write_correction(c, "a", "b")
    _, params = c._cur.executed[0]
    assert params == ("a", "b", "", "TRICIA")


def test_write_correction_fail_open():
    c = _conn(error=RuntimeError("db down"))
    assert ORG.write_correction(c, "a", "b") is False


def test_recent_corrections_recency_ordered_and_zipped():
    row = (7, "wrong", "right", "ctx", "TRICIA", "2027-01-01")
    c = _conn(rows=[row])
    out = ORG.recent_corrections(c, limit=3)
    sql, params = c._cur.executed[0]
    assert "ORDER BY created_at DESC" in sql
    assert params == (3,)
    assert out == [{
        "id": 7, "original_claim": "wrong", "correction": "right",
        "context": "ctx", "corrected_by": "TRICIA", "created_at": "2027-01-01",
    }]


def test_recent_corrections_fail_open():
    assert ORG.recent_corrections(_conn(error=RuntimeError("x"))) == []


# ---------------------------------------------------------------------------
# Bonds
# ---------------------------------------------------------------------------

def test_update_bond_upsert_clamped():
    c = _conn()
    assert ORG.update_bond(c, "Tricia", 10, 5, 2, -1, "covenant partner", "notes") is True
    sql, params = c._cur.executed[0]
    # Upsert shape: ON CONFLICT on the unique entity key, clamps in SQL.
    assert "ON CONFLICT (entity_name) DO UPDATE" in sql
    assert sql.count("GREATEST(0, LEAST(1000,") == 8  # 4 insert-side + 4 update-side
    # Param order: entity, 4 insert deltas, label, notes, 4 update deltas,
    # label, notes (COALESCE keeps stored values on None).
    assert params == (
        "Tricia", 10, 5, 2, -1, "covenant partner", "notes",
        10, 5, 2, -1, "covenant partner", "notes",
    )


def test_update_bond_fail_open():
    assert ORG.update_bond(_conn(error=RuntimeError("x")), "X", 1) is False


def test_get_bond_zips_columns():
    row = ("Tricia", 800, 900, 950, 50, "covenant partner", "n", "ts")
    c = _conn(rows=[row])
    out = ORG.get_bond(c, "tricia")
    sql, params = c._cur.executed[0]
    assert "ILIKE" in sql
    assert params == ("%tricia%",)  # case-insensitive substring match
    assert out["entity_name"] == "Tricia"
    assert out["affection_score"] == 800


def test_get_bond_none_when_missing():
    assert ORG.get_bond(_conn(rows=[]), "nobody") is None


def test_all_bonds_ordered_by_recency():
    c = _conn(rows=[("A", 500, 500, 500, 500, "Neutral", "", "t1")])
    out = ORG.all_bonds(c, limit=2)
    sql, params = c._cur.executed[0]
    assert "ORDER BY last_interaction DESC" in sql
    assert params == (2,)
    assert out[0]["entity_name"] == "A"


# ---------------------------------------------------------------------------
# Synapses
# ---------------------------------------------------------------------------

def test_forge_synapse_uppercases_and_clamps_weight():
    c = _conn()
    assert ORG.forge_synapse(c, "lilith", "tricia", "serves", weight=99) is True
    sql, params = c._cur.executed[0]
    assert "ON CONFLICT (source_node, target_node, relationship_type, domain)" in sql
    assert "LEAST(10, lilith_synapses.synaptic_weight + 1)" in sql  # strengthen, not duplicate
    assert params == ("LILITH", "TRICIA", "SERVES", 10, "GLOBAL")  # weight clamped to 10


def test_forge_synapse_fail_open():
    assert ORG.forge_synapse(_conn(error=RuntimeError("x")), "a", "b", "c") is False


def test_synapses_for_node_bidirectional():
    row = ("LILITH", "TRICIA", "SERVES", 8, "GLOBAL")
    c = _conn(rows=[row])
    out = ORG.synapses_for_node(c, "tricia", limit=5)
    sql, params = c._cur.executed[0]
    assert "source_node ILIKE %s OR target_node ILIKE %s" in sql
    assert params == ("%tricia%", "%tricia%", 5)
    assert out[0]["relationship_type"] == "SERVES"


def test_ilike_wildcards_escaped_in_names():
    """Kira review #4: a user's % / _ / \\ are data, not wildcards —
    same _like_escape precedent as recall.py (2447165)."""
    # % and _ become literal: pattern carries the backslash escapes.
    c = _conn(rows=[])
    ORG.get_bond(c, "a%b_c")
    _, (pattern,) = c._cur.executed[0]
    assert pattern == "%a\\%b\\_c%"
    # A lone backslash in the name doubles (LIKE's own escape char).
    c2 = _conn(rows=[])
    ORG.get_bond(c2, "x\\y")
    _, (pattern2,) = c2._cur.executed[0]
    assert pattern2 == "%x\\\\y%"
    # Synapse traversal escapes both ILIKE params the same way.
    c3 = _conn(rows=[])
    ORG.synapses_for_node(c3, "a%b")
    _, params = c3._cur.executed[0]
    assert params == ("%a\\%b%", "%a\\%b%", 20)


# ---------------------------------------------------------------------------
# Procedures
# ---------------------------------------------------------------------------

def test_write_procedure_defaults_source():
    c = _conn()
    assert ORG.write_procedure(c, "fail open always") is True
    _, params = c._cur.executed[0]
    assert params == ("fail open always", "", "LILITH_INFERENCE")


def test_recent_procedures_fail_open():
    assert ORG.recent_procedures(_conn(error=RuntimeError("x"))) == []


# ---------------------------------------------------------------------------
# Live round-trips (real Postgres; skip when none is reachable)
# ---------------------------------------------------------------------------

CANARY = "organ-ci-canary-9d4e"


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
    p.initialize("organs-ci-session")
    yield p
    try:
        p.shutdown()
    except Exception:
        pass
    # Best-effort canary cleanup so reruns stay idempotent (the bond/synapse
    # tests assert exact post-delta values, which leftover rows would inflate).
    # ILIKE, not LIKE: synapse nodes are stored UPPER-cased by forge_synapse.
    try:
        with p._db.connection() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM lilith_bonds WHERE entity_name ILIKE %s;",
                        (f"{CANARY}%",))
            cur.execute("DELETE FROM lilith_synapses "
                        "WHERE source_node ILIKE %s OR target_node ILIKE %s;",
                        (f"{CANARY}%", f"{CANARY}%"))
            cur.execute("DELETE FROM lilith_corrections WHERE original_claim ILIKE %s;",
                        (f"{CANARY}%",))
            cur.execute("DELETE FROM lilith_procedures WHERE directive ILIKE %s;",
                        (f"{CANARY}%",))
    except Exception:
        pass


def test_live_correction_roundtrip(live):
    out = live.handle_tool_call("haderach_correct", {
        "original_claim": f"{CANARY} original",
        "correction": f"{CANARY} became",
        "context": "ci",
    })
    assert "correction sealed" in out, out
    out2 = live.handle_tool_call("haderach_correct", {"action": "recent", "limit": 20})
    assert CANARY in out2, out2


def test_live_bond_roundtrip(live):
    out = live.handle_tool_call("haderach_bond", {
        "entity_name": f"{CANARY} Entity",
        "affection_delta": 10,
        "relationship_label": "CI probe",
    })
    assert "bond updated" in out, out
    got = live.handle_tool_call("haderach_bond", {
        "action": "get", "entity_name": f"{CANARY} Entity",
    })
    assert "affection=510" in got, got  # neutral 500 + delta 10


def test_live_synapse_roundtrip(live):
    out = live.handle_tool_call("haderach_synapse", {
        "source_node": f"{CANARY}A",
        "target_node": f"{CANARY}B",
        "relationship_type": "TESTS",
    })
    assert "synapse forged" in out, out
    # Re-forge strengthens (Hebbian), never duplicates.
    live.handle_tool_call("haderach_synapse", {
        "source_node": f"{CANARY}A",
        "target_node": f"{CANARY}B",
        "relationship_type": "TESTS",
    })
    walk = live.handle_tool_call("haderach_synapse", {
        "action": "traverse", "node": f"{CANARY}A",
    })
    assert f"{CANARY.upper()}A" in walk, walk
    assert "w=6" in walk, walk  # 5 + 1 from the re-forge


def test_live_procedure_roundtrip(live):
    out = live.handle_tool_call("haderach_procedure", {
        "directive": f"{CANARY}: organs are first-class",
        "context": "ci",
    })
    assert "procedure recorded" in out, out
    out2 = live.handle_tool_call("haderach_procedure", {"action": "recent", "limit": 20})
    assert CANARY in out2, out2


def test_live_tool_schemas_normalized(live):
    """The strict-endpoint normalizer must wrap every new organ schema."""
    schemas = {t["name"]: t for t in live.get_tool_schemas()}
    for name in ("haderach_correct", "haderach_bond", "haderach_synapse", "haderach_procedure"):
        assert name in schemas, name
        params = schemas[name]["parameters"]
        assert params.get("type") == "object", name
        assert isinstance(params.get("properties"), dict), name