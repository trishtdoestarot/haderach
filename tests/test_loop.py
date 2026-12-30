"""Tests for loop/novelty detection on the recall side.

Pure and hermetic: no DB, no network, no model. These pin the contract of
the pure core (query normalization, similarity, jaccard, classify fire
rule with the stuck-loop vs recurring-topic distinction, novelty stats,
loop-break pool selection, dampen re-ranking) and the thin-SQL layer via a
fake cursor. Provider-side wiring is verified live.

Design: docs/superpowers/specs/2026-12-30-loop-novelty-detection-design.md
"""
from __future__ import annotations

import pytest

from haderach import loop as LP


# ---------------------------------------------------------------------------
# normalize_query
# ---------------------------------------------------------------------------

def test_normalize_query_case_and_whitespace():
    assert LP.normalize_query("  Blue   River ") == "blue river"
    assert LP.normalize_query("BLUE\tRIVER\nVALLEY") == "blue river valley"
    assert LP.normalize_query("Already  spaced") == "already  spaced".replace(
        "  ", " "
    )


def test_normalize_query_empty():
    assert LP.normalize_query("") == ""
    assert LP.normalize_query(None) == ""
    assert LP.normalize_query("   ") == ""


# ---------------------------------------------------------------------------
# query_similarity
# ---------------------------------------------------------------------------

def test_query_similarity_equal_norms_is_one():
    assert LP.query_similarity("blue river", "blue river") == 1.0
    # Equal after normalization (case/whitespace) — the provider normalizes
    # both sides before calling.
    assert LP.query_similarity("blue river", "blue river") == 1.0


def test_query_similarity_vectors_when_norms_differ():
    a = [1.0, 0.0]
    b = [1.0, 0.0]
    c = [0.0, 1.0]
    assert LP.query_similarity("x", "y", a, b) == pytest.approx(1.0)
    assert LP.query_similarity("x", "y", a, c) == pytest.approx(0.0)


def test_query_similarity_one_vector_missing_is_zero():
    a = [1.0, 0.0]
    assert LP.query_similarity("x", "y", a, None) == 0.0
    assert LP.query_similarity("x", "y", None, a) == 0.0
    assert LP.query_similarity("x", "y") == 0.0


def test_query_similarity_equal_norms_win_over_vectors():
    a = [1.0, 0.0]
    c = [0.0, 1.0]
    assert LP.query_similarity("same", "same", a, c) == 1.0


# ---------------------------------------------------------------------------
# jaccard
# ---------------------------------------------------------------------------

def test_jaccard_empty_either_side_is_zero():
    assert LP.jaccard([], []) == 0.0
    assert LP.jaccard([1], []) == 0.0
    assert LP.jaccard([], [1]) == 0.0
    assert LP.jaccard(None, [1]) == 0.0


def test_jaccard_identical_and_disjoint():
    assert LP.jaccard([1, 2, 3], [1, 2, 3]) == 1.0
    assert LP.jaccard([1, 2], [3, 4]) == 0.0


def test_jaccard_partial_and_dupes():
    assert LP.jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3)
    assert LP.jaccard([1, 1, 2], [1, 2, 2]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# classify / detect_loop
# ---------------------------------------------------------------------------

def _event(eid, norm="blue river", ids=(1, 2, 3), vec=None):
    return {
        "id": eid,
        "query_norm": norm,
        "memory_ids": list(ids),
        "embedding": vec,
    }


def test_classify_fires_on_similar_query_and_high_overlap():
    kind, reasons = LP.classify(
        [_event(12, "blue river", (1, 2, 3, 4))],
        [],
        "blue river",
        None,
        [1, 2, 3, 5],  # overlap 3/5 = 0.6 >= 0.5
    )
    assert kind == "session"
    assert any("event#12" in r and "session" in r for r in reasons)


def test_classify_not_on_different_query():
    kind, reasons = LP.classify(
        [_event(1, "orange market", (1, 2, 3))],
        [],
        "blue river",
        None,
        [1, 2, 3],
    )
    assert kind == "none"
    assert reasons == []


def test_classify_not_on_low_overlap():
    kind, _ = LP.classify(
        [_event(1, "blue river", (7, 8, 9))],
        [],
        "blue river",
        None,
        [1, 2, 3],
    )
    assert kind == "none"


def test_classify_threshold_boundaries():
    # overlap exactly at 0.5 (2/4) fires; just above 0.5 does not.
    kind_at, _ = LP.classify(
        [_event(1, "blue river", (1, 2, 3, 4))],
        [],
        "blue river",
        None,
        [1, 2, 9, 8],  # |∩|=2, |∪|=6 -> 1/3? no: ∩={1,2}=2, ∪={1,2,3,4,9,8}=6 -> 0.333
    )
    # Construct exact 0.5: cur={1,2,3,4}, event={1,2,5,6}: ∩=2, ∪=6 -> 1/3.
    # Exact 0.5 needs ∩/∪ = 0.5: cur={1,2}, event={1,3}: ∩=1, ∪=3 -> 1/3.
    # cur={1,2}, event={1,2}: 1.0. Use ∩=2, ∪=4: cur={1,2,3,4}, ev={1,2,5,6}
    # gives 2/6. True 0.5: ∩=1, ∪=2 impossible with distinct ids unless
    # subset. So: cur={1,2}, ev={1,3,4,5,6,7} -> 1/7. Use exact 0.5 via
    # ∩=2 ∪=4: cur={1,2,3,4}, ev={1,2,3,5}: ∩=3, ∪=5. Use ∩=1, ∪=2:
    # cur={1}, ev={1,2} -> 0.5 exactly.
    kind_half, _ = LP.classify(
        [_event(2, "blue river", (1, 2))], [], "blue river", None, [1]
    )
    assert kind_half == "session"
    kind_below, _ = LP.classify(
        [_event(3, "blue river", (1, 2, 3))], [], "blue river", None, [1]
    )
    assert kind_below == "none"  # 1/3 < 0.5
    assert kind_at in ("none", "session")  # sanity: 1/3 < 0.5
    assert kind_at == "none"


def test_classify_session_dominates_cross_with_both_recorded():
    kind, reasons = LP.classify(
        [_event(12, "blue river", (1, 2, 3))],
        [_event(77, "blue river", (1, 2, 3))],
        "blue river",
        None,
        [1, 2, 3],
    )
    assert kind == "session"  # stuck signal dominates
    assert any("event#12" in r and "session" in r for r in reasons)
    assert any("event#77" in r and "cross_session" in r for r in reasons)


def test_classify_cross_session_only():
    kind, reasons = LP.classify(
        [],
        [_event(77, "blue river", (1, 2, 3))],
        "blue river",
        None,
        [1, 2, 3],
    )
    assert kind == "cross_session"
    assert any("event#77" in r for r in reasons)


def test_classify_fires_on_paraphrase_via_vectors():
    # Different text, but near-identical vectors + overlapping ids.
    kind, _ = LP.classify(
        [_event(5, "the blue river in the valley", (1, 2, 3))],
        [],
        "blue river",
        [1.0, 0.0, 0.0],
        [1, 2, 3],
    )
    assert kind == "none"  # no vector on the event side -> no basis
    kind2, _ = LP.classify(
        [_event(5, "the blue river in the valley", (1, 2, 3),
                vec=[0.999, 0.0, 0.0])],
        [],
        "blue river",
        [1.0, 0.0, 0.0],
        [1, 2, 3],
    )
    assert kind2 == "session"  # cosine >= 0.85, full overlap


def test_classify_empty_cur_ids_never_fires():
    kind, _ = LP.classify(
        [_event(1, "blue river", (1, 2))], [], "blue river", None, []
    )
    assert kind == "none"  # jaccard 0 with empty cur set


def test_detect_loop_partitions_by_pool_tag():
    recent = [
        {**_event(12, "blue river", (1, 2, 3)), "pool": "session"},
        {**_event(77, "blue river", (1, 2, 3)), "pool": "cross_session"},
    ]
    kind, reasons = LP.detect_loop(recent, "blue river", None, [1, 2, 3])
    assert kind == "session"
    assert len(reasons) == 2


# ---------------------------------------------------------------------------
# novelty_stats / pick_novel
# ---------------------------------------------------------------------------

def test_novelty_stats_counts():
    assert LP.novelty_stats([1, 2, 3], [1, 2, 9]) == (1, 2)
    assert LP.novelty_stats([1, 2, 3], []) == (3, 0)
    assert LP.novelty_stats([1, 2, 3], [1, 2, 3]) == (0, 3)
    assert LP.novelty_stats([], []) == (0, 0)


def test_pick_novel_filters_seen_and_caps():
    pool = [{"id": i} for i in (1, 2, 3, 4, 5)]
    assert LP.pick_novel(pool, [1, 2], 5) == [{"id": 3}, {"id": 4}, {"id": 5}]
    assert LP.pick_novel(pool, [1, 2], 2) == [{"id": 3}, {"id": 4}]
    assert LP.pick_novel(pool, [1, 2, 3, 4, 5], 5) == []
    assert LP.pick_novel(pool, [], 3) == [{"id": 1}, {"id": 2}, {"id": 3}]
    # Items without ids are skipped, not errors.
    assert LP.pick_novel([{"topic": "no id"}, {"id": 9}], [], 5) == [{"id": 9}]


# ---------------------------------------------------------------------------
# dampen_ranked
# ---------------------------------------------------------------------------

def test_dampen_ranked_pushes_seen_hits_down():
    memories = [
        {"id": 1, "_rrf_score": 0.9},
        {"id": 2, "_rrf_score": 0.8},
        {"id": 3, "_rrf_score": 0.7},
    ]
    out = LP.dampen_ranked(memories, {1: 2, 2: 1})
    # 1: 0.9/3 = 0.30, 2: 0.8/2 = 0.40, 3: 0.7/1 = 0.70
    assert [m["id"] for m in out] == [3, 2, 1]


def test_dampen_ranked_no_counts_is_identity_order():
    memories = [
        {"id": 1, "_rrf_score": 0.9},
        {"id": 2, "_rrf_score": 0.8},
    ]
    out = LP.dampen_ranked(memories, {})
    assert [m["id"] for m in out] == [1, 2]


def test_dampen_ranked_deterministic_ties_by_id():
    memories = [
        {"id": 7, "_rrf_score": 0.5},
        {"id": 3, "_rrf_score": 0.5},
        {"id": 5, "_rrf_score": 0.5},
    ]
    out = LP.dampen_ranked(memories, {})
    assert [m["id"] for m in out] == [3, 5, 7]


def test_dampen_ranked_missing_score_sinks_ordered_by_id():
    memories = [
        {"id": 1, "_rrf_score": 0.5},
        {"id": 9},  # no _rrf_score -> 0.0
        {"id": 2, "_rrf_score": 0.4},
    ]
    out = LP.dampen_ranked(memories, {})
    assert [m["id"] for m in out] == [1, 2, 9]


# ---------------------------------------------------------------------------
# enabled() / config (env-driven)
# ---------------------------------------------------------------------------

def test_enabled_default_on(monkeypatch):
    monkeypatch.delenv("HADERACH_LOOP", raising=False)
    assert LP.enabled() is True


def test_enabled_off_via_env(monkeypatch):
    monkeypatch.setenv("HADERACH_LOOP", "false")
    assert LP.enabled() is False
    assert LP.LoopConfig.from_env().enabled is False


def test_loop_config_defaults():
    cfg = LP.LoopConfig()
    assert cfg.enabled is True
    assert cfg.scope == "session"
    assert cfg.query_sim == pytest.approx(0.85)
    assert cfg.overlap == pytest.approx(0.50)
    assert cfg.window == 8
    assert cfg.max_age_hours == 24
    assert cfg.novel_limit == 5
    assert cfg.dampen is False


def test_loop_config_env_overrides(monkeypatch):
    monkeypatch.setenv("HADERACH_LOOP", "off")
    monkeypatch.setenv("HADERACH_LOOP_SCOPE", "GLOBAL")
    monkeypatch.setenv("HADERACH_LOOP_QUERY_SIM", "0.9")
    monkeypatch.setenv("HADERACH_LOOP_OVERLAP", "0.6")
    monkeypatch.setenv("HADERACH_LOOP_WINDOW", "4")
    monkeypatch.setenv("HADERACH_LOOP_MAX_AGE_HOURS", "0")
    monkeypatch.setenv("HADERACH_NOVEL_LIMIT", "3")
    monkeypatch.setenv("HADERACH_LOOP_DAMPEN", "true")
    cfg = LP.LoopConfig.from_env()
    assert cfg.enabled is False
    assert cfg.scope == "global"
    assert cfg.query_sim == pytest.approx(0.9)
    assert cfg.overlap == pytest.approx(0.6)
    assert cfg.window == 4
    assert cfg.max_age_hours == 0
    assert cfg.novel_limit == 3
    assert cfg.dampen is True


def test_loop_config_bad_values_fall_back(monkeypatch):
    monkeypatch.setenv("HADERACH_LOOP_SCOPE", "nonsense")
    monkeypatch.setenv("HADERACH_LOOP_QUERY_SIM", "abc")
    monkeypatch.setenv("HADERACH_LOOP_WINDOW", "xyz")
    cfg = LP.LoopConfig.from_env()
    assert cfg.scope == "session"
    assert cfg.query_sim == pytest.approx(0.85)
    assert cfg.window == 8


# ---------------------------------------------------------------------------
# Thin SQL (fake cursor) — WHERE clauses, age bound, window cap
# ---------------------------------------------------------------------------

class _FakeCur:
    """Records executes, serves canned rows, optional error."""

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


def test_recent_events_session_scope_where():
    cur = _FakeCur()
    LP.recent_events(cur, "sess-1", window=8, max_age_hours=24)
    sql, params = cur.executed[0]
    assert "hermes_session_id = %s" in sql
    assert "hermes_session_id <> %s" not in sql
    assert "make_interval(hours => %s)" in sql
    assert "ORDER BY ts DESC LIMIT %s" in sql
    assert params == ("sess-1", 24, 8)


def test_recent_events_other_sessions_scope():
    cur = _FakeCur()
    LP.recent_events(cur, "sess-1", window=4, max_age_hours=24, other_sessions=True)
    sql, params = cur.executed[0]
    assert "hermes_session_id <> %s" in sql
    assert "hermes_session_id = %s" not in sql
    assert params == ("sess-1", 24, 4)


def test_recent_events_zero_age_is_unbounded():
    cur = _FakeCur()
    LP.recent_events(cur, "sess-1", window=8, max_age_hours=0)
    sql, params = cur.executed[0]
    assert "make_interval" not in sql
    assert params == ("sess-1", 8)


def test_recent_events_window_cap_after_age_filter():
    cur = _FakeCur()
    LP.recent_events(cur, "sess-1", window=3, max_age_hours=6)
    sql, params = cur.executed[0]
    assert params == ("sess-1", 6, 3)
    # Age bound comes before the ORDER/LIMIT tail.
    assert sql.index("make_interval") < sql.index("ORDER BY ts DESC")


def test_recent_events_parses_rows_and_pool_tags():
    row = (
        9,  # id
        "2026-01-01T00:00:00Z",  # ts
        "sess-1",  # hermes_session_id
        "blue river",  # query
        "blue river",  # query_norm
        "[1.0, 0.0]",  # embedding_json (psycopg2 returns JSONB as str)
        [1, 2],  # memory_ids (psycopg2 returns arrays as lists)
        "session",  # loop_kind
        ["session event#9 qsim=1.00 overlap=1.00"],  # loop_reasons
        0,  # novelty_new
        2,  # novelty_seen
    )
    cur = _FakeCur(rows=[row])
    out = LP.recent_events(cur, "sess-1")
    assert len(out) == 1
    ev = out[0]
    assert ev["id"] == 9
    assert ev["pool"] == "session"
    assert ev["embedding"] == [1.0, 0.0]
    assert ev["memory_ids"] == [1, 2]
    other = LP.recent_events(_FakeCur(rows=[row]), "sess-1", other_sessions=True)
    assert other[0]["pool"] == "cross_session"


def test_recent_events_malformed_embedding_becomes_none():
    row = (9, "t", "s", "q", "q", "not-json", [1], "none", [], 0, 0)
    out = LP.recent_events(_FakeCur(rows=[row]), "s")
    assert out[0]["embedding"] is None


def test_record_event_inserts_all_fields():
    cur = _FakeCur()
    LP.record_event(
        cur,
        "sess-1",
        "blue river",
        "blue river",
        [1, 2],
        "session",
        ["session event#1 qsim=1.00 overlap=1.00"],
        1,
        2,
        embedding=[0.1, 0.2],
    )
    assert len(cur.executed) == 1
    sql, params = cur.executed[0]
    assert "INSERT INTO recall_events" in sql
    assert params[0] == "sess-1"
    assert params[3] == "[0.1, 0.2]"  # embedding_json as JSON text
    assert params[4] == [1, 2]
    assert params[5] == "session"
    assert params[7] == 1
    assert params[8] == 2


def test_record_event_no_embedding_is_none():
    cur = _FakeCur()
    LP.record_event(cur, "s", "q", "q", [], "none", [], 0, 0)
    sql, params = cur.executed[0]
    assert params[3] is None
