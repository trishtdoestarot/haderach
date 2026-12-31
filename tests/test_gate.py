"""Tests for the commit gate (provenance normalization)."""
from __future__ import annotations

from haderach.gate import SOURCES, accepted_sources, commit_gate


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


# ---------------------------------------------------------------------------
# Configurable extra source names (honest deployment provenance)
# ---------------------------------------------------------------------------

def test_gate_accepts_configured_extra_sources(monkeypatch):
    # Deployment-specific honest names (Lilith's flag): once configured,
    # preserved verbatim on new writes instead of degrading to UNKNOWN.
    monkeypatch.setenv("HADERACH_EXTRA_SOURCES", "LILITH_INFERENCE,TRICIA")
    v = commit_gate("lilith_inference", "FACT", None, None)
    assert v["source"] == "LILITH_INFERENCE"
    assert "not in known set" not in v["note"]
    v2 = commit_gate("TRICIA", "PREFERENCE", None, None)
    assert v2["source"] == "TRICIA"
    assert "not in known set" not in v2["note"]


def test_gate_unconfigured_source_still_unknown(monkeypatch):
    # Without the env declaration, the gate's old behavior holds.
    monkeypatch.delenv("HADERACH_EXTRA_SOURCES", raising=False)
    v = commit_gate("LILITH_INFERENCE", "FACT", None, None)
    assert v["source"] == "UNKNOWN"
    assert "not in known set" in v["note"]


def test_accepted_sources_dedupe_and_skip_base(monkeypatch):
    # Lowercase input is normalized; base names are not duplicated;
    # repeats collapse; base vocabulary order is preserved.
    monkeypatch.setenv("HADERACH_EXTRA_SOURCES", "tricia, USER ,TRICIA,")
    assert accepted_sources() == SOURCES + ("TRICIA",)
    monkeypatch.setenv("HADERACH_EXTRA_SOURCES", "")
    assert accepted_sources() == SOURCES
