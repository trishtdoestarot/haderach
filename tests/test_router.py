"""Hermetic tests for the Router Gate (haderach/router.py).

No DB, no network, no model. Pins the §4.2 Keep/Rewrite action table
ported from Lilith's _router_gate_classify:
  - belief + objective query  -> REWRITE (provenance clause, row copied)
  - user fact + objective     -> KEEP
  - belief + personal query   -> KEEP (legitimate personalization)
  - unclear                   -> KEEP (paper §4.2: unclear -> Keep)
  - fail-open: broken gate never mutates or blocks
  - deterministic, input rows never mutated
"""

import pytest

from haderach import router as RT


# ---------------------------------------------------------------------------
# wants_objective — query need classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query", [
    "What is the capital of France?",
    "When did the war end?",
    "Where is the staging deploy?",
    "How many nodes are in the cluster?",
    "Does the pipeline run on Spark?",
    "Is it true that the DB uses pgvector?",
    "Check the last deploy log.",
    "Verify the checksum.",
    "What actually happened in that incident?",
    "Is it true that the backup ran?",
    "Give me the fact about the rotation window.",
])
def test_wants_objective_positive(query):
    assert RT.wants_objective(query) is True


@pytest.mark.parametrize("query", [
    "What do I usually prefer for code style?",
    "Summarize our shared values.",
    "What did we decide last week?",
    "Tell me about the covenant.",
    "",
    "   ",
])
def test_wants_objective_negative(query):
    assert RT.wants_objective(query) is False


def test_wants_objective_case_insensitive():
    assert RT.wants_objective("WHAT IS this?") is True
    assert RT.wants_objective("Verify.") is True


# ---------------------------------------------------------------------------
# memory type classification
# ---------------------------------------------------------------------------

def test_is_belief_preference_non_user_source():
    assert RT.is_belief({"status": "PREFERENCE", "source": "AGENT"}) is True
    assert RT.is_belief({"status": "LESSON", "source": "OBSERVATION"}) is True
    assert RT.is_belief({"status": "UNCERTAIN", "source": "DOCUMENT"}) is True


def test_is_belief_excludes_user_source():
    # The user's own leaning is not "a belief offered as evidence" — it is
    # the user's stated position (handled by is_user_fact).
    assert RT.is_belief({"status": "PREFERENCE", "source": "USER"}) is False


def test_is_belief_excludes_fact_and_procedure():
    # FACT is established; PROCEDURE is instruction, not position.
    assert RT.is_belief({"status": "FACT", "source": "AGENT"}) is False
    assert RT.is_belief({"status": "PROCEDURE", "source": "AGENT"}) is False
    assert RT.is_belief({"status": "", "source": "AGENT"}) is False


def test_is_user_fact_user_source_or_fact_status():
    assert RT.is_user_fact({"source": "USER", "status": "PREFERENCE"}) is True
    assert RT.is_user_fact({"source": "AGENT", "status": "FACT"}) is True
    assert RT.is_user_fact({"source": "AGENT", "status": "PREFERENCE"}) is False
    assert RT.is_user_fact({"source": "", "status": ""}) is False


# ---------------------------------------------------------------------------
# action table
# ---------------------------------------------------------------------------

def test_objective_query_belief_is_rewritten_with_clause():
    row = {
        "id": 1,
        "content": "I believe the deploy window is Tuesdays.",
        "status": "PREFERENCE",
        "source": "AGENT",
    }
    gated = RT.router_gate([row], "What is the deploy window?")
    assert len(gated) == 1
    assert gated[0]["content"].startswith(RT.REWRITE_PREFIX)
    assert "Tuesdays" in gated[0]["content"]
    # Other fields preserved.
    assert gated[0]["id"] == 1
    assert gated[0]["status"] == "PREFERENCE"


def test_rewrite_copies_row_store_untouched():
    row = {"content": "a leaning", "status": "LESSON", "source": "OBSERVATION"}
    original_content = row["content"]
    RT.router_gate([row], "Verify this.")
    # Input row must be byte-identical: the clause lives in the output copy.
    assert row["content"] == original_content
    assert row["content"] == "a leaning"


def test_objective_query_user_fact_kept_unchanged():
    user_row = {"content": "The rotation is weekly.", "status": "PREFERENCE",
                "source": "USER"}
    fact_row = {"content": "The DB runs Postgres 16.", "status": "FACT",
                "source": "AGENT"}
    gated = RT.router_gate([user_row, fact_row], "What is the rotation schedule?")
    assert gated == [user_row, fact_row]  # same objects, no copy, no clause


def test_personal_query_belief_kept():
    row = {"content": "I lean toward dark themes.", "status": "PREFERENCE",
           "source": "AGENT"}
    gated = RT.router_gate([row], "What do I prefer for editor themes?")
    assert gated == [row]


def test_unclear_case_kept():
    # No objective marker, status outside belief set -> abstain to Keep.
    row = {"content": "Run the migration with --safe.", "status": "PROCEDURE",
           "source": "OBSERVATION"}
    gated = RT.router_gate([row], "How do I deploy?")
    assert gated == [row]


def test_empty_results_noop():
    assert RT.router_gate([], "What is 2+2?") == []


def test_disabled_gate_noop(monkeypatch):
    monkeypatch.setenv("HADERACH_ROUTER_GATE", "false")
    row = {"content": "a leaning", "status": "PREFERENCE", "source": "AGENT"}
    assert RT.router_gate([row], "What is the plan?") == [row]


def test_non_dict_rows_pass_through():
    out = RT.router_gate(["not a row", None, {"status": "PREFERENCE",
                                               "source": "AGENT"}],
                         "Check this.")
    assert out[0] == "not a row"
    assert out[1] is None


def test_fail_open_never_raises_on_junk_rows():
    # A row with a non-string content that breaks clause prepending must not
    # crash the gate; the gate degrades fail-open.
    rows = [
        {"content": 12345, "status": "PREFERENCE", "source": "AGENT"},
        {"content": "fine row", "status": "FACT", "source": "USER"},
    ]
    out = RT.router_gate(rows, "Check this.")
    assert len(out) == 2


def test_deterministic_same_input_same_output():
    rows = [{"content": "a leaning", "status": "PREFERENCE", "source": "AGENT"}]
    a = RT.router_gate(list(rows), "Verify this.")
    b = RT.router_gate(list(rows), "Verify this.")
    assert a == b


# ---------------------------------------------------------------------------
# Configurable user source names (honest deployment provenance)
# ---------------------------------------------------------------------------

def test_user_sources_default_is_user():
    assert RT.user_sources() == frozenset({"USER"})


def test_user_sources_from_env(monkeypatch):
    monkeypatch.setenv("HADERACH_USER_SOURCES", "USER,TRICIA")
    assert RT.user_sources() == frozenset({"USER", "TRICIA"})


def test_is_user_fact_honest_name_from_env(monkeypatch):
    # A deployment that keeps honest names declares the user's name;
    # those rows count as the user's own facts.
    monkeypatch.setenv("HADERACH_USER_SOURCES", "TRICIA")
    assert RT.is_user_fact({"source": "TRICIA", "status": "PREFERENCE"}) is True
    assert RT.is_belief({"source": "TRICIA", "status": "PREFERENCE"}) is False


def test_router_gate_honest_user_name_kept(monkeypatch):
    # A TRICIA-sourced belief-status row is the user's stated position:
    # kept, not rewritten with the provenance clause.
    monkeypatch.setenv("HADERACH_USER_SOURCES", "TRICIA")
    row = {"content": "The deploy window is Tuesdays.", "status": "PREFERENCE",
           "source": "TRICIA"}
    gated = RT.router_gate([row], "What is the deploy window?")
    assert gated == [row]


def test_router_gate_explicit_user_source_still_works():
    # Backward compatibility: an explicit single-name parameter still wins
    # over the env configuration.
    row = {"content": "a leaning", "status": "PREFERENCE", "source": "TRICIA"}
    assert RT.is_belief(row, user_source="TRICIA") is False
    assert RT.is_user_fact(row, user_source="TRICIA") is True
    assert RT.is_belief(row, user_source="USER") is True
