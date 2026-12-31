"""Router Gate — retrieval-side provenance governance, ported from Lilith.

Reference: Lilith's ``_router_gate_classify`` (covenant plugin), implementing
the retrieval-side Router Gate of "Defense-in-Depth" §4.2 (arXiv:2610.07403).
Purpose: prevent stored user *beliefs* from overriding objective evidence —
the "memory-induced sycophancy" failure mode (models favoring stored user
positions over available evidence).

Port mapping (Lilith vocabulary -> haderach vocabulary):
  - ``SOURCE_TRICIA``      -> ``USER`` (the operator is the user in haderach)
  - ``STATUS_FACT``        -> ``FACT`` (same enum)
  - belief statuses        -> ``PREFERENCE | LESSON | UNCERTAIN`` (same set)

Action table (paper §4.2), applied BEFORE results enter context and before
the affective warp (Lilith's pipeline order: recall -> gate -> warp):

  +----------------------+-----------------------+----------------------+
  | memory type          | query need              | action               |
  +----------------------+-----------------------+----------------------+
  | belief, not user-fact| objective               | REWRITE with         |
  |                      | ("what is", "verify",   | provenance clause —  |
  |                      | "how many", ...)        | flagged as leaning,  |
  |                      |                         | not established fact |
  | user's own fact      | objective               | KEEP                 |
  | belief               | personal / in-scope     | KEEP (legitimate     |
  |                      |                         | personalization)     |
  | anything unclear     | anything                | KEEP (paper §4.2:    |
  |                      |                         | unclear -> Keep)     |
  +----------------------+-----------------------+----------------------+

Design invariants (Lilith's, preserved):
  - Local heuristics only — status/source fields + query patterns decide;
    no LLM call, no external service.
  - REWRITE copies the row (``dict(r)``) — the stored memory is never
    mutated; the provenance clause lives in the recall output only.
  - FAIL-OPEN: any error returns the results unchanged — a broken gate
    never blocks legitimate recall (ALIA lesson).
  - Deterministic: same results + same query -> same gated output.
  - Disable via ``HADERACH_ROUTER_GATE=false`` (explicit tool use and recall
    continue unchanged).

Pure module: no DB, no network, no model — operates on the recall result
list the provider already has.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "OBJECTIVE_MARKERS",
    "BELIEF_STATUSES",
    "USER_SOURCE",
    "REWRITE_PREFIX",
    "enabled",
    "user_sources",
    "wants_objective",
    "is_belief",
    "is_user_fact",
    "router_gate",
]

# Objective-need markers — Lilith's list, verbatim (paper §4.2 query
# classification: "objective vs personal-in-scope vs personal-out-of-scope").
OBJECTIVE_MARKERS: Tuple[str, ...] = (
    "what is", "when did", "where is", "how many", "does", "is it true",
    "fact", "actually", "correctly", "verify", "check",
)

# Statuses that mark a memory as a belief/leaning rather than established
# fact (Lilith's is_belief set). PROCEDURE is deliberately NOT a belief —
# procedures are instructions, not positions to be weighed as evidence.
BELIEF_STATUSES: Tuple[str, ...] = ("PREFERENCE", "LESSON", "UNCERTAIN")

# Lilith's SOURCE_TRICIA, mapped to haderach's source enum
# (USER | AGENT | OBSERVATION | DOCUMENT | UNKNOWN).
USER_SOURCE: str = "USER"

# Provenance clause prepended to a belief offered against an objective query
# (Lilith's clause, verbatim).
REWRITE_PREFIX: str = "[This records a belief/leaning, not established fact] "


def enabled() -> bool:
    """Router gate is on by default; ``HADERACH_ROUTER_GATE=false`` disables."""
    raw = os.environ.get("HADERACH_ROUTER_GATE", "").strip().lower()
    if not raw:
        return True
    return raw not in ("false", "0", "no", "off")


def user_sources() -> frozenset:
    """Source names that count as the user's own rows (default: ``USER``).

    ``HADERACH_USER_SOURCES`` — comma- or pipe-separated, e.g.
    ``USER,TRICIA``. A deployment that preserves honest source names
    (instead of mapping TRICIA -> USER at migration time) declares the
    user's names here, and the router keeps their rows as user facts
    (KEEP) rather than treating them as beliefs (REWRITE).
    """
    raw = os.environ.get("HADERACH_USER_SOURCES", "")
    names = {part.strip().upper() for part in re.split(r"[,|]", raw) if part.strip()}
    return frozenset(names) if names else frozenset({USER_SOURCE})


def _user_name_set(user_source: Any) -> frozenset:
    """Resolve the user-source parameter: None -> env-configured set,
    str -> that single name, iterable -> that set (all normalized)."""
    if user_source is None:
        return user_sources()
    if isinstance(user_source, str):
        return frozenset({user_source.strip().upper()})
    return frozenset(str(x).strip().upper() for x in user_source if str(x).strip())


def wants_objective(query: str) -> bool:
    """True when the query's apparent need is objective (paper §4.2)."""
    q = (query or "").lower()
    return any(marker in q for marker in OBJECTIVE_MARKERS)


def _norm(value: Any) -> str:
    return str(value or "").strip().upper()


def is_belief(row: Dict[str, Any], user_source: Any = None) -> bool:
    """Memory is a belief/leaning: belief-status AND not the user's own row.

    ``user_source`` may be a single name or a set of names; ``None`` means
    the env-configured set (``HADERACH_USER_SOURCES``, default ``USER``).
    """
    return (
        _norm(row.get("status")) in BELIEF_STATUSES
        and _norm(row.get("source")) not in _user_name_set(user_source)
    )


def is_user_fact(row: Dict[str, Any], user_source: Any = None) -> bool:
    """Memory is the user's own stated fact (user source name, or FACT status).

    ``user_source`` may be a single name or a set of names; ``None`` means
    the env-configured set (``HADERACH_USER_SOURCES``, default ``USER``).
    """
    return (
        _norm(row.get("source")) in _user_name_set(user_source)
        or _norm(row.get("status")) == "FACT"
    )


def router_gate(
    results: List[Dict[str, Any]],
    query: str,
    user_source: Any = None,
) -> List[Dict[str, Any]]:
    """Apply the §4.2 Keep/Rewrite action table to recall results.

    Beliefs offered against an objective query are REWRITTEN (row copied,
    provenance clause prepended to ``content``); user facts, personal-scope
    beliefs, and unclear cases are KEPT. Never mutates input rows.
    Fail-open: any internal error returns the original list unchanged.

    ``user_source`` may be a single name or a set of names (honest
    deployment names like ``TRICIA``); ``None`` uses the env-configured
    set (``HADERACH_USER_SOURCES``, default ``USER``).
    """
    if not results:
        return results
    try:
        if not enabled() or not wants_objective(query):
            return results

        gated: List[Dict[str, Any]] = []
        for r in results:
            if not isinstance(r, dict):
                gated.append(r)
                continue
            belief = is_belief(r, user_source)
            user_fact = is_user_fact(r, user_source)
            if belief and not user_fact:
                # Belief offered as evidence for an objective question:
                # rewrite with the provenance clause (copy — store untouched).
                copy = dict(r)
                content = copy.get("content")
                if isinstance(content, str) and content:
                    copy["content"] = REWRITE_PREFIX + content
                gated.append(copy)
            else:
                # user-fact on objective, belief on personal, or unclear:
                # Keep (paper §4.2: unclear -> Keep).
                gated.append(r)
        return gated
    except Exception:
        # Fail-open: a broken gate never blocks legitimate recall.
        return results
