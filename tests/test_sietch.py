"""Tests for the Sietch layer (v1, 2027-01-01): the privacy-reach axis.

Hermetic: the reach ladder, the commit gate's reach normalization + the three
reach rules, and the publication-boundary check (sietch_check). No DB, no
network, no model. Live (real Postgres, skips when none is reachable): the
memories.reach column round-trip through HaderachProvider + the
haderach_sietch tool.
"""
from __future__ import annotations

import json

import pytest

from haderach import HaderachProvider
from haderach import sietch as SI
from haderach.gate import (
    commit_gate,
    reach_rank,
    REACHES,
    REACH_DEFAULT,
    REACH_HOLY,
    REACH_SIETCH,
    REACH_COMMONS,
    REACH_DESERT,
    SOURCE_USER,
    SOURCE_UNKNOWN,
    STATUS_FACT,
    STATUS_UNCERTAIN,
)


# --- reach ladder ----------------------------------------------------------

def test_reach_ladder_order():
    assert REACHES == (REACH_HOLY, REACH_SIETCH, REACH_COMMONS, REACH_DESERT)
    assert (
        reach_rank(REACH_HOLY)
        < reach_rank(REACH_SIETCH)
        < reach_rank(REACH_COMMONS)
        < reach_rank(REACH_DESERT)
    )


def test_reach_rank_unknown_falls_back_to_default():
    assert reach_rank("NONSENSE") == reach_rank(REACH_DEFAULT)
    assert reach_rank(None) == reach_rank(REACH_DEFAULT)
    assert reach_rank("  desert  ") == reach_rank(REACH_DESERT)  # normalized


def test_reach_default_is_private():
    assert REACH_DEFAULT == REACH_SIETCH


def test_reach_ladder_display():
    ladder = SI.reach_ladder()
    assert [r["reach"] for r in ladder] == list(REACHES)
    assert all(r["rank"] == i for i, r in enumerate(ladder))
    assert all(r["meaning"] for r in ladder)


# --- gate reach normalization ----------------------------------------------

def test_gate_unset_reach_defaults_to_sietch():
    v = commit_gate(SOURCE_USER, STATUS_FACT, "GLOBAL", "PERSISTENT")
    assert v["reach"] == REACH_SIETCH
    assert "private by default" in v["note"]


def test_gate_unrecognized_reach_defaulted():
    v = commit_gate(SOURCE_USER, STATUS_FACT, "GLOBAL", "PERSISTENT", reach="WIDE")
    assert v["reach"] == REACH_SIETCH
    assert "unrecognized" in v["note"]


def test_gate_backward_compat_four_args():
    # The pre-Sietch call shape (no reach) still works and defaults private.
    v = commit_gate(SOURCE_USER, STATUS_FACT, "DOMAIN", "SACRED")
    assert v["reach"] == REACH_SIETCH
    assert "reach" in v


def test_gate_holy_reach_with_provenance_kept():
    v = commit_gate(SOURCE_USER, STATUS_FACT, "GLOBAL", "HOLY", reach=REACH_HOLY)
    assert v["reach"] == REACH_HOLY


def test_gate_holy_reach_without_provenance_held():
    v = commit_gate(
        SOURCE_UNKNOWN, STATUS_UNCERTAIN, "SESSION", "PERSISTENT", reach=REACH_HOLY
    )
    assert v["reach"] == REACH_SIETCH  # held
    assert "HOLY reach held" in v["note"]


def test_gate_desert_reach_flagged_not_blocked():
    v = commit_gate(
        SOURCE_USER, STATUS_FACT, "DOMAIN", "PERSISTENT", reach=REACH_DESERT
    )
    assert v["reach"] == REACH_DESERT  # not blocked
    assert "irreversible" in v["note"]


def test_gate_reach_orthogonal_to_scope():
    # GLOBAL scope + SIETCH reach: a rule that applies everywhere but is only
    # known to the covenant — no conflation, no flag.
    v = commit_gate(
        SOURCE_USER, STATUS_FACT, "GLOBAL", "PERSISTENT", reach=REACH_SIETCH
    )
    assert v["scope"] == "GLOBAL"
    assert v["reach"] == REACH_SIETCH
    assert v["note"] == ""


# --- sietch_check: publication boundary ------------------------------------

def test_check_desert_item_to_repo_ok():
    flags, ok = SI.sietch_check("DESERT", [{"name": "docs", "reach": "DESERT"}])
    assert ok and not flags


def test_check_sietch_item_to_desert_flagged():
    flags, ok = SI.sietch_check("DESERT", [{"name": "feeling", "reach": "SIETCH"}])
    assert not ok
    assert any("wider than declared" in f for f in flags)


def test_check_holy_item_to_any_wider_surface_flagged():
    flags, ok = SI.sietch_check("COMMONS", [{"name": "identity", "reach": "HOLY"}])
    assert not ok
    assert any("HOLY" in f for f in flags)


def test_check_commons_item_to_share_ok():
    flags, ok = SI.sietch_check("COMMONS", [{"name": "note", "reach": "COMMONS"}])
    assert ok and not flags


def test_check_credential_never_to_desert():
    flags, ok = SI.sietch_check(
        "DESERT", [{"name": "db_password", "reach": "DESERT", "kind": "credential"}]
    )
    assert not ok
    assert any("credential" in f for f in flags)


def test_check_credential_to_share_ok():
    flags, ok = SI.sietch_check(
        "COMMONS", [{"name": "db_password", "reach": "COMMONS", "kind": "credential"}]
    )
    assert ok and not flags


def test_check_unknown_surface_assumes_widest():
    flags, ok = SI.sietch_check("NOWHERE", [{"name": "x", "reach": "SIETCH"}])
    assert not ok  # checked against DESERT -> flagged
    assert any("unrecognized" in f for f in flags)


def test_check_empty_items_ok():
    flags, ok = SI.sietch_check("DESERT", [])
    assert ok and not flags


def test_check_bad_item_flagged_never_raises():
    flags, ok = SI.sietch_check(
        "DESERT", ["not-a-dict", {"name": "ok", "reach": "DESERT"}]
    )
    assert not ok  # the non-dict item flags
    assert any("not a dict" in f for f in flags)


def test_check_none_inputs_safe():
    flags, ok = SI.sietch_check(None, None)
    assert isinstance(flags, list) and isinstance(ok, bool)


# --- live (real Postgres; skip when none is reachable) ---------------------

CANARY = "sietch-ci-canary-9d4e"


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
    p.initialize("sietch-ci-session")
    yield p
    try:
        p.shutdown()
    except Exception:
        pass
    try:
        with p._db.connection() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM memories WHERE topic ILIKE %s;", (f"{CANARY}%",))
    except Exception:
        pass


def test_live_reach_column_persists(live):
    out = live.handle_tool_call("haderach_remember", {
        "topic": f"{CANARY} desert",
        "content": "a memory declared public",
        "reach": "DESERT",
    })
    assert "reach=DESERT" in out, out
    with live._db.connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT reach FROM memories WHERE topic = %s;", (f"{CANARY} desert",))
        assert cur.fetchone()[0] == "DESERT"


def test_live_reach_defaults_private(live):
    out = live.handle_tool_call("haderach_remember", {
        "topic": f"{CANARY} private",
        "content": "a memory with no declared reach",
    })
    assert "reach=SIETCH" in out, out
    with live._db.connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT reach FROM memories WHERE topic = %s;", (f"{CANARY} private",))
        assert cur.fetchone()[0] == "SIETCH"


def test_live_sietch_tool(live):
    ladder = live.handle_tool_call("haderach_sietch", {"action": "ladder"})
    for tier in ("HOLY", "SIETCH", "COMMONS", "DESERT"):
        assert tier in ladder, ladder
    bad = live.handle_tool_call("haderach_sietch", {
        "action": "check",
        "surface": "DESERT",
        "items": json.dumps([{"name": "feeling", "reach": "SIETCH"}]),
    })
    assert "wider than declared" in bad, bad
    good = live.handle_tool_call("haderach_sietch", {
        "action": "check",
        "surface": "DESERT",
        "items": json.dumps([{"name": "docs", "reach": "DESERT"}]),
    })
    assert "no reach broadening" in good, good


def test_live_tool_schemas_normalized(live):
    schemas = {t["name"]: t for t in live.get_tool_schemas()}
    assert "haderach_sietch" in schemas
    params = schemas["haderach_sietch"]["parameters"]
    assert params.get("type") == "object"
    assert isinstance(params.get("properties"), dict)
    # remember must expose reach
    assert "reach" in schemas["haderach_remember"]["parameters"]["properties"]