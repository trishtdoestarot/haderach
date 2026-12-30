"""Tests for the Loom (weaving subsystem).

Pure and hermetic: no DB, no network, no model. These pin the contract of
the pure layer (Jaccard keep/swap, working-set load/keep/swap, prefix-pinned
weave with per-tier caps, associative traversal, status reporting, env
config) and the thin-SQL layer via a fake cursor. Provider-side wiring is
verified live.
"""
from __future__ import annotations

import json

import pytest

from haderach import loom as L


# ---------------------------------------------------------------------------
# jaccard
# ---------------------------------------------------------------------------

def test_jaccard_both_empty_is_one():
    assert L.jaccard([], []) == 1.0


def test_jaccard_identical_is_one():
    assert L.jaccard([1, 2, 3], [1, 2, 3]) == 1.0


def test_jaccard_disjoint_is_zero():
    assert L.jaccard([1, 2], [3, 4]) == 0.0


def test_jaccard_partial():
    # |{1,2} ∩ {2,3}| = 1, |union| = 3
    assert L.jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3)
    # Sets, not multisets — duplicates don't inflate.
    assert L.jaccard([1, 1, 2], [1, 2, 2]) == pytest.approx(1.0)


def test_jaccard_one_side_empty():
    assert L.jaccard([1], []) == 0.0
    assert L.jaccard([], [1]) == 0.0


# ---------------------------------------------------------------------------
# should_keep
# ---------------------------------------------------------------------------

def test_should_keep_threshold_boundary_keeps():
    # overlap >= threshold -> keep (the contract says >=)
    loaded = [1, 2, 3]
    cands = [1, 2, 4]  # Jaccard = |{1,2}| / |{1,2,3,4}| = 0.5 exactly
    assert L.should_keep(loaded, cands, swap_similarity=0.5) is True
    assert L.should_keep(loaded, cands, swap_similarity=0.51) is False


def test_should_keep_high_overlap_keeps_low_swaps():
    loaded = [1, 2, 3, 4]
    cands = [1, 2, 3, 5]  # Jaccard 3/5 = 0.6
    assert L.should_keep(loaded, cands, swap_similarity=0.5) is True
    assert L.should_keep(loaded, cands, swap_similarity=0.7) is False
    # Jaccard 1/3 sits between the two thresholds.
    assert L.should_keep([1, 2], [1, 3], swap_similarity=0.3) is True
    assert L.should_keep([1, 2], [1, 3], swap_similarity=0.4) is False


# ---------------------------------------------------------------------------
# update_working_set
# ---------------------------------------------------------------------------

def test_update_working_set_cold_start_loads():
    cands = [{"id": i} for i in (1, 2, 3)]
    new, action = L.update_working_set([], cands)
    assert action == "load"
    assert [m["id"] for m in new] == [1, 2, 3]


def test_update_working_set_stable_stimulus_keeps_and_tops_up():
    loaded = [{"id": 1}, {"id": 2}]
    cands = [{"id": 1}, {"id": 2}, {"id": 3}]  # Jaccard 2/3 >= 0.5
    new, action = L.update_working_set(loaded, cands, swap_similarity=0.5)
    assert action == "keep"
    # Loaded order preserved, new candidate appended, no dupes.
    assert [m["id"] for m in new] == [1, 2, 3]


def test_update_working_set_shifted_stimulus_swaps():
    loaded = [{"id": 1}, {"id": 2}]
    cands = [{"id": 9}, {"id": 10}]  # Jaccard 0 < 0.7
    new, action = L.update_working_set(loaded, cands, swap_similarity=0.7)
    assert action == "swap"
    assert [m["id"] for m in new] == [9, 10]


def test_update_working_set_swap_caps_at_working_max():
    loaded = [{"id": i} for i in (1, 2, 3)]
    cands = [{"id": i} for i in range(1, 10)]  # Jaccard 3/9 < 0.7 -> swap
    new, action = L.update_working_set(
        loaded, cands, swap_similarity=0.7, working_max=5
    )
    assert action == "swap"
    assert len(new) == 5


def test_update_working_set_keep_respects_max():
    loaded = [{"id": 1}, {"id": 2}]
    cands = [{"id": i} for i in (1, 2, 3, 4)]  # Jaccard 0.5 >= 0.5 -> keep
    new, action = L.update_working_set(
        loaded, cands, swap_similarity=0.5, working_max=2
    )
    assert action == "keep"
    assert len(new) == 2
    assert [m["id"] for m in new] == [1, 2]


def test_update_working_set_no_candidates_keeps_loaded():
    loaded = [{"id": 1}]
    new, action = L.update_working_set(loaded, [])
    assert action == "keep"
    assert new == loaded


def test_update_working_set_ignores_none_ids():
    loaded = [{"id": None}, {"id": 1}]
    cands = [{"id": None}, {"id": 2}]  # Jaccard({1},{2}) = 0 < 0.5 -> swap
    new, action = L.update_working_set(loaded, cands, swap_similarity=0.5)
    assert action == "swap"
    assert [m["id"] for m in new] == [2]


# ---------------------------------------------------------------------------
# weave
# ---------------------------------------------------------------------------

def test_weave_pins_prefix_first_and_marks_pinned():
    prefix = [{"id": 1, "tier": "HOLY", "topic": "core"}]
    memories = [{"id": 2, "tier": "PERSISTENT", "topic": "a"}]
    out = L.weave(prefix, memories)
    assert out[0]["id"] == 1
    assert out[0]["_pinned"] is True
    assert out[0]["_via"] == "loom:identity"
    assert [m["id"] for m in out] == [1, 2]


def test_weave_dedupes_prefix_wins():
    prefix = [{"id": 1}]
    memories = [{"id": 1}, {"id": 2}]
    out = L.weave(prefix, memories)
    assert [m["id"] for m in out] == [1, 2]
    assert out[0].get("_pinned") is True


def test_weave_applies_per_tier_caps():
    prefix = []
    memories = [{"id": i, "tier": "EPHEMERAL"} for i in range(10)]
    out = L.weave(prefix, memories)
    assert len(out) == 4  # EPHEMERAL cap = 4


def test_weave_caps_are_per_tier_not_global():
    prefix = []
    memories = (
        [{"id": i, "tier": "EPHEMERAL"} for i in range(10)]
        + [{"id": 100 + i, "tier": "SACRED"} for i in range(10)]
    )
    out = L.weave(prefix, memories)
    # EPHEMERAL capped at 4, SACRED capped at 6 — caps don't pool.
    assert len(out) == 10


def test_weave_custom_tier_caps_override():
    prefix = []
    memories = [{"id": i, "tier": "EPHEMERAL"} for i in range(10)]
    out = L.weave(prefix, memories, tier_caps={"EPHEMERAL": 2})
    assert len(out) == 2


def test_weave_unknown_tier_falls_back_to_persistent_cap():
    prefix = []
    memories = [{"id": i, "tier": "SOMETHING_ELSE"} for i in range(20)]
    out = L.weave(prefix, memories)
    assert len(out) == 8  # PERSISTENT fallback cap


def test_weave_skips_none_ids():
    prefix = [{"id": None}]
    memories = [{"id": None}, {"id": 5}]
    out = L.weave(prefix, memories)
    assert [m["id"] for m in out] == [5]


# ---------------------------------------------------------------------------
# associative_neighbors
# ---------------------------------------------------------------------------

class _FakeIndex:
    def __init__(self, neighbors, size=10):
        self._neighbors = neighbors
        self.size = size

    def neighbors(self, node_id, layer=0, limit=5):
        return self._neighbors.get(node_id, [])


def test_associative_neighbors_walks_layer0_and_dedupes():
    index = _FakeIndex({
        1: [(0.1, 10), (0.2, 11)],
        2: [(0.1, 11), (0.3, 12)],  # 11 already seen
    })
    docs = [{"id": 10}, {"id": 11}, {"id": 12}]
    out = L.associative_neighbors(index, [1, 2], (lambda ids: docs), limit=6)
    assert [d["id"] for d in out] == [10, 11, 12]
    assert all("loom:assoc" in d["_via"] for d in out)


def test_associative_neighbors_excludes_and_caps():
    index = _FakeIndex({1: [(0.1, 10), (0.2, 11), (0.3, 12)]})
    docs = [{"id": 10}, {"id": 11}, {"id": 12}]
    out = L.associative_neighbors(
        index, [1], (lambda ids: docs), limit=2, exclude=[10]
    )
    assert [d["id"] for d in out] == [11, 12]  # 10 excluded, cap 2


def test_associative_neighbors_fail_open_on_broken_index():
    class Boom:
        size = 5

        def neighbors(self, node_id, layer=0, limit=5):
            raise RuntimeError("boom")

    assert L.associative_neighbors(Boom(), [1], (lambda ids: [{"id": 1}])) == []


def test_associative_neighbors_fail_open_on_broken_fetcher():
    index = _FakeIndex({1: [(0.1, 10)]})

    def boom(ids):
        raise RuntimeError("fetch failed")

    assert L.associative_neighbors(index, [1], boom) == []


def test_associative_neighbors_empty_paths():
    # No index at all.
    assert L.associative_neighbors(None, [1], (lambda ids: [])) == []
    # Zero-size index (empty graph).
    class Tiny:
        size = 0

        def neighbors(self, node_id, layer=0, limit=5):
            return [(0.1, 10)]

    assert L.associative_neighbors(Tiny(), [1], (lambda ids: [{"id": 10}])) == []
    # Edges exist but the fetcher returns nothing for them.
    index = _FakeIndex({1: [(0.1, 99)]})
    assert L.associative_neighbors(index, [1], (lambda ids: [])) == []
    # Index with no edges for the seeds.
    assert L.associative_neighbors(
        _FakeIndex({}), [1], (lambda ids: [{"id": 1}])
    ) == []


# ---------------------------------------------------------------------------
# working_set_status
# ---------------------------------------------------------------------------

def test_working_set_status_reports_state():
    threads = [{"id": 1, "topic": "thread-one"}, {"id": 2, "topic": "thread-two"}]
    st = L.working_set_status(
        threads,
        working_max=12,
        swap_similarity=0.7,
        resonance_floor=0.0,
        last_swap_action="load",
    )
    assert st["working_set_size"] == 2
    assert st["working_memory_max"] == 12
    assert st["resonance_floor"] == 0.0
    assert st["swap_similarity"] == 0.7
    assert st["last_swap_action"] == "load"
    assert st["current_threads"] == ["thread-one", "thread-two"]


def test_working_set_status_truncates_long_topics():
    st = L.working_set_status([{"topic": "x" * 100}])
    assert len(st["current_threads"][0]) == 50


# ---------------------------------------------------------------------------
# LoomConfig (env-driven, never hardcoded)
# ---------------------------------------------------------------------------

def test_loom_config_env_overrides(monkeypatch):
    monkeypatch.setenv("HADERACH_LOOM", "false")
    monkeypatch.setenv("HADERACH_LOOM_WORKING_MAX", "4")
    monkeypatch.setenv("HADERACH_LOOM_SWAP_SIMILARITY", "0.55")
    monkeypatch.setenv("HADERACH_LOOM_PREFIX", "3")
    monkeypatch.setenv("HADERACH_LOOM_ASSOC_LIMIT", "2")
    monkeypatch.setenv("HADERACH_LOOM_RESONANCE_FLOOR", "0.1")
    cfg = L.LoomConfig.from_env()
    assert cfg.enabled is False
    assert cfg.working_max == 4
    assert cfg.swap_similarity == pytest.approx(0.55)
    assert cfg.prefix_limit == 3
    assert cfg.assoc_limit == 2
    assert cfg.resonance_floor == pytest.approx(0.1)


def test_loom_config_defaults_on():
    cfg = L.LoomConfig()
    assert cfg.enabled is True
    assert cfg.working_max == L.DEFAULT_WORKING_MAX
    assert cfg.swap_similarity == L.DEFAULT_SWAP_SIMILARITY
    assert cfg.resonance_floor == L.DEFAULT_RESONANCE_FLOOR
    assert cfg.prefix_limit == L.DEFAULT_PREFIX_LIMIT
    assert cfg.assoc_limit == L.DEFAULT_ASSOC_LIMIT


def test_loom_config_bad_env_falls_back(monkeypatch):
    monkeypatch.setenv("HADERACH_LOOM_WORKING_MAX", "not-a-number")
    monkeypatch.setenv("HADERACH_LOOM_SWAP_SIMILARITY", "nope")
    cfg = L.LoomConfig.from_env()
    assert cfg.working_max == L.DEFAULT_WORKING_MAX
    assert cfg.swap_similarity == L.DEFAULT_SWAP_SIMILARITY


# ---------------------------------------------------------------------------
# Thin SQL (fake cursor) — fail-open everywhere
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
    def __init__(self, rows=None, error=None):
        self._rows, self._error = rows, error
        self.cur = None

    def cursor(self):
        self.cur = _FakeCur(rows=self._rows, error=self._error)
        return self.cur


def test_select_identity_prefix_maps_rows():
    row = (7, "2026-01-01", "core identity", "content",
           "USER", "FACT", "GLOBAL", "HOLY", 95)
    conn = _FakeConn(rows=[row])
    out = L.select_identity_prefix(conn, limit=8)
    assert out[0]["id"] == 7
    assert out[0]["tier"] == "HOLY"
    assert out[0]["veracity"] == 95
    sql, params = conn.cur.executed[0]
    assert "HOLY" in sql and "SACRED" in sql
    assert params == (8,)


def test_select_identity_prefix_fail_open():
    assert L.select_identity_prefix(_FakeConn(error=RuntimeError("no table"))) == []


def test_load_working_set_parses_json_string_and_list():
    data = [{"id": 1, "topic": "a"}, {"id": 2, "topic": "b"}]
    # Stored as JSON string (text path) — must parse.
    assert L.load_working_set(_FakeConn(rows=[(json.dumps(data),)])) == data
    # Stored as already-decoded list (psycopg2 jsonb) — pass through.
    assert L.load_working_set(_FakeConn(rows=[(data,)])) == data
    # Empty value, missing row, malformed payload, error — all [].
    assert L.load_working_set(_FakeConn(rows=[(None,)])) == []
    assert L.load_working_set(_FakeConn(rows=[])) == []
    assert L.load_working_set(_FakeConn(rows=[("not-json",)])) == []
    assert L.load_working_set(_FakeConn(rows=[(42,)])) == []
    assert L.load_working_set(_FakeConn(error=RuntimeError("x"))) == []


def test_save_working_set_upserts_and_swallows_errors():
    conn = _FakeConn()
    L.save_working_set(conn, [{"id": 1}], "load")
    assert len(conn.cur.executed) == 1
    sql, params = conn.cur.executed[0]
    assert "ON CONFLICT (id) DO UPDATE" in sql
    assert json.loads(params[0]) == [{"id": 1}]
    assert params[1] == "load"
    # Fail-open: a write error is swallowed, never raised.
    L.save_working_set(_FakeConn(error=RuntimeError("no table")), [{"id": 1}], "swap")
