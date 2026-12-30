"""Tests for the commit gate (provenance normalization)."""
from __future__ import annotations

from mnemosyne.gate import commit_gate


def test_gate_normalizes_unknowns():
    v = commit_gate(None, None, None, None)
    assert v["source"] == "UNKNOWN"
    assert v["status"] == "UNCERTAIN"
    assert v["scope"] == "SESSION"
    assert v["tier"] == "PERSISTENT"
    assert v["veracity"] == 30  # honest veracity follows UNCERTAIN status
    assert "capped to SESSION" in v["note"]


def test_gate_holds_silent_promotion_to_sacred():
    # Unattributed, unsettled content trying to jump to SACRED must be held.
    v = commit_gate(None, None, "GLOBAL", "SACRED")
    assert v["tier"] == "PERSISTENT"
    assert "held at PERSISTENT" in v["note"]


def test_gate_allows_declared_sacred():
    v = commit_gate("USER", "LESSON", "GLOBAL", "SACRED")
    assert v["tier"] == "SACRED"
    assert v["source"] == "USER"
    assert v["status"] == "LESSON"
    assert "LESSON promoted" in v["note"]
    assert "global scope asserted explicitly for sacred content" in v["note"]


def test_gate_veracity_follows_status():
    assert commit_gate("USER", "FACT", None, None)["veracity"] == 90
    assert commit_gate("USER", "UNCERTAIN", None, None)["veracity"] == 30
    assert commit_gate("USER", "PREFERENCE", None, None)["veracity"] == 65
    assert commit_gate("USER", "PROCEDURE", None, None)["veracity"] == 85


def test_gate_case_insensitive_and_strips():
    v = commit_gate("  user ", "  fact ", None, None)
    assert v["source"] == "USER"
    assert v["status"] == "FACT"


def test_gate_never_raises_on_garbage():
    v = commit_gate(object(), object(), object(), object())  # type: ignore[arg-type]
    assert v["source"] == "UNKNOWN"
    assert v["status"] == "UNCERTAIN"
    assert v["veracity"] == 50
