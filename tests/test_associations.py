"""Tests for associative plasticity (activation-based reinforcement).

Pure and hermetic: no DB, no network, no model. These pin the contract of
the pure layer (pair normalization, saturating weight, fusion scoring,
upsert semantics); the provider-side wiring is verified live.
"""
from __future__ import annotations

import pytest

from mnemosyne import associations as A


def test_normalize_pair_orders_and_rejects_self():
    assert A.normalize_pair(7, 3) == (3, 7)
    assert A.normalize_pair(3, 7) == (3, 7)
    assert A.normalize_pair(1, 2) == (1, 2)
    with pytest.raises(ValueError):
        A.normalize_pair(5, 5)


def test_coactivation_pairs_dedupes_and_orders():
    # Duplicates and order in the input set must not matter.
    assert A.coactivation_pairs([4, 2, 4, 1]) == [(1, 2), (1, 4), (2, 4)]
    assert A.coactivation_pairs([1, 2]) == [(1, 2)]
    assert A.coactivation_pairs([]) == []
    assert A.coactivation_pairs([9]) == []


def test_weight_monotone_saturating():
    assert A.weight(0) == 0.0
    assert A.weight(-3) == 0.0
    ws = [A.weight(k) for k in range(1, 50)]
    assert all(a < b for a, b in zip(ws, ws[1:]))   # strictly increasing
    assert all(w < 1.0 for w in ws)                  # saturates, never reaches 1
    # k = tau → 1 - e^-1
    assert A.weight(5) == pytest.approx(1.0 - 0.3678794, abs=1e-4)
    # Larger tau → slower saturation at the same k.
    assert A.weight(5, tau=10.0) < A.weight(5, tau=5.0)


def test_fused_score_reinforcement_beats_weak_similarity():
    # A weakly-similar but heavily reinforced path outranks a stronger
    # one that has never been co-activated. This is the learning.
    assert A.fused_score(0.55, k=20) > A.fused_score(0.70, k=0)
    # Zero activations → pure similarity.
    assert A.fused_score(0.7, k=0) == pytest.approx(0.7)
    # Zero beta → reinforcement disabled.
    assert A.fused_score(0.7, k=10, b=0.0) == pytest.approx(0.7)
    # Monotone in k for fixed sim.
    assert A.fused_score(0.5, k=1) < A.fused_score(0.5, k=5) < A.fused_score(0.5, k=20)


class _FakeCur:
    """Minimal cursor: records executes, serves canned fetchall rows."""

    def __init__(self, rows=None):
        self.executed = []
        self._rows = rows or []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


def test_record_activations_batches_and_collapses_reverses():
    cur = _FakeCur()
    # Two distinct pairs, plus a reversed duplicate of the first.
    n = A.record_activations(cur, [(9, 3), (3, 9), (1, 2)], source="recall")
    assert n == 2                      # (9,3)&(3,9) collapse to (3,9); plus (1,2)
    assert len(cur.executed) == 1      # single batched round-trip
    sql, params = cur.executed[0]
    assert "ON CONFLICT (a, b)" in sql
    assert "activations = associations.activations + 1" in sql
    assert "VALUES" in sql
    assert params[0] == "recall"       # source bound first (the SELECT)
    # canonical (a < b) pairs, in first-seen order
    assert (params[1], params[2]) == (3, 9)
    assert (params[3], params[4]) == (1, 2)


def test_record_activations_dedupes_to_single_pair():
    cur = _FakeCur()
    n = A.record_activations(cur, [(9, 3), (3, 9)], source="recall")
    assert n == 1
    sql, params = cur.executed[0]
    assert params[1:] == (3, 9)


def test_record_activations_empty_is_noop():
    cur = _FakeCur()
    assert A.record_activations(cur, [], source="recall") == 0
    assert cur.executed == []


def test_load_weights_pair_lookup():
    cur = _FakeCur(rows=[(3, 9, 4), (1, 2, 1)])
    w = A.load_weights(cur, [9, 3, 1, 2])
    assert w[(3, 9)] == 4
    assert w[(1, 2)] == 1
    sql, params = cur.executed[0]
    assert params[0] == [1, 2, 3, 9]  # sorted unique set
    # Fewer than two distinct ids → no query at all.
    quiet = _FakeCur()
    assert A.load_weights(quiet, [4, 4]) == {}
    assert quiet.executed == []


def test_top_associations_shape():
    cur = _FakeCur(rows=[(1, 2, 7, "associate", "topic-a", "topic-b")])
    top = A.top_associations(cur, limit=3)
    assert top == [{
        "a": 1, "b": 2, "activations": 7, "last_source": "associate",
        "topic_a": "topic-a", "topic_b": "topic-b",
    }]


def test_env_toggles_default_on(monkeypatch):
    monkeypatch.delenv("MNEMOSYNE_ASSOC", raising=False)
    assert A.enabled() is True
    for off in ("false", "off", "0"):
        monkeypatch.setenv("MNEMOSYNE_ASSOC", off)
        assert A.enabled() is False
    monkeypatch.setenv("MNEMOSYNE_ASSOC", "auto")
    assert A.enabled() is True
    monkeypatch.setenv("MNEMOSYNE_ASSOC_TAU", "10")
    assert A.tau() == 10.0
    monkeypatch.setenv("MNEMOSYNE_ASSOC_BETA", "0.25")
    assert A.beta() == 0.25
