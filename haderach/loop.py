"""Loop/novelty detection on the recall side.

The recall path is a pure function of the query — an agent that re-asks
the same (or lightly rephrased) question gets the same hits back and
burns turns re-reading what it already has. This module adds a durable
recall-history layer (``recall_events``) so the store can:

(a) flag "this is a loop — you've seen these",
(b) report what is genuinely new in a result set (novelty counts),
(c) break the loop: best *unseen* items + a pivot hint.

Key distinction: a same-session repeat is a "stuck" loop (agent circling
the same question); the same query/hits surfacing in OTHER sessions is a
recurring topic — established context, not a failure mode. Both pools are
evaluated and the verdict is labeled by kind: ``none | session |
cross_session``.

Pure core (unit-testable without a DB) + thin SQL helpers (cursor-in,
provider calls) — same pattern as affect.py / loom.py. No LLM anywhere.
Design: docs/superpowers/specs/2026-12-30-loop-novelty-detection-design.md
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .embeddings import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration (env-driven, HADERACH_* convention — same posture as
# Phase 4's τ/β: defaults are starting points, fully tunable without code)
# ---------------------------------------------------------------------------

DEFAULT_QUERY_SIM = 0.85
DEFAULT_OVERLAP = 0.50
DEFAULT_WINDOW = 8
DEFAULT_MAX_AGE_HOURS = 24
DEFAULT_NOVEL_LIMIT = 5
DEFAULT_SCOPE = "session"  # session | global (Honcho-style cross-session)


def _flag(v: Optional[str], default: bool) -> bool:
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


def _int(v: Optional[str], default: int) -> int:
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _float(v: Optional[str], default: float) -> float:
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


@dataclass(frozen=True)
class LoopConfig:
    """Effective loop-layer configuration (from env)."""

    enabled: bool = True
    scope: str = DEFAULT_SCOPE
    query_sim: float = DEFAULT_QUERY_SIM
    overlap: float = DEFAULT_OVERLAP
    window: int = DEFAULT_WINDOW
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS
    novel_limit: int = DEFAULT_NOVEL_LIMIT
    dampen: bool = False

    @classmethod
    def from_env(cls) -> "LoopConfig":
        scope = (os.getenv("HADERACH_LOOP_SCOPE") or DEFAULT_SCOPE).strip().lower()
        if scope not in ("session", "global"):
            scope = DEFAULT_SCOPE
        return cls(
            enabled=_flag(os.getenv("HADERACH_LOOP"), True),
            scope=scope,
            query_sim=_float(os.getenv("HADERACH_LOOP_QUERY_SIM"), DEFAULT_QUERY_SIM),
            overlap=_float(os.getenv("HADERACH_LOOP_OVERLAP"), DEFAULT_OVERLAP),
            window=_int(os.getenv("HADERACH_LOOP_WINDOW"), DEFAULT_WINDOW),
            max_age_hours=_int(
                os.getenv("HADERACH_LOOP_MAX_AGE_HOURS"), DEFAULT_MAX_AGE_HOURS
            ),
            novel_limit=_int(os.getenv("HADERACH_NOVEL_LIMIT"), DEFAULT_NOVEL_LIMIT),
            dampen=_flag(os.getenv("HADERACH_LOOP_DAMPEN"), False),
        )


def enabled() -> bool:
    """Master switch (default ON — verdicts are informational)."""
    return _flag(os.getenv("HADERACH_LOOP"), True)


# ---------------------------------------------------------------------------
# Pure core
# ---------------------------------------------------------------------------

def normalize_query(q: str) -> str:
    """Casefold, collapse whitespace, strip."""
    return " ".join((q or "").casefold().split())


def query_similarity(
    norm_a: str,
    norm_b: str,
    vec_a: Optional[Sequence[float]] = None,
    vec_b: Optional[Sequence[float]] = None,
) -> float:
    """1.0 when the normalized queries are equal; else cosine of the two
    vectors when both are present; else 0.0 (honest: no basis to compare)."""
    if norm_a and norm_a == norm_b:
        return 1.0
    if vec_a is not None and vec_b is not None and len(vec_a) == len(vec_b):
        return cosine_similarity(list(vec_a), list(vec_b))
    return 0.0


def jaccard(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Jaccard overlap of two id sequences. 0.0 when either set is empty
    (unlike loom.jaccard, whose both-empty case is a degenerate 'keep')."""
    sa, sb = set(a or ()), set(b or ())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def classify(
    recent_same_session: Sequence[Dict[str, Any]],
    recent_other_sessions: Sequence[Dict[str, Any]],
    cur_norm: str,
    cur_vec: Optional[Sequence[float]],
    cur_ids: Sequence[int],
    cfg: Optional[LoopConfig] = None,
) -> Tuple[str, List[str]]:
    """Apply the fire rule separately to each pool.

    An event fires a loop when
    ``query_similarity(cur, event) >= cfg.query_sim`` AND
    ``jaccard(cur_ids, event_ids) >= cfg.overlap``.

    Returns ``(kind, reasons)`` with kind in ``none | session |
    cross_session``. Both pools firing -> ``session`` (the stuck signal
    dominates) and the cross-session evidence is still recorded in
    ``reasons``. Each reason names the pool, the event id, and both
    measured values (e.g. "session event#12 qsim=0.92 overlap=0.75").
    """
    cfg = cfg or LoopConfig()
    cur_set = set(cur_ids or ())

    def pool_reasons(events: Sequence[Dict[str, Any]], pool_name: str) -> List[str]:
        out: List[str] = []
        for ev in events or ():
            ev_norm = ev.get("query_norm") or ""
            ev_vec = ev.get("embedding")
            ev_ids = ev.get("memory_ids") or []
            qsim = query_similarity(cur_norm, ev_norm, cur_vec, ev_vec)
            overlap = jaccard(cur_set, ev_ids)
            if qsim >= cfg.query_sim and overlap >= cfg.overlap:
                out.append(
                    f"{pool_name} event#{ev.get('id')} "
                    f"qsim={qsim:.2f} overlap={overlap:.2f}"
                )
        return out

    session_reasons = pool_reasons(recent_same_session, "session")
    cross_reasons = pool_reasons(recent_other_sessions, "cross_session")
    if session_reasons:
        # Stuck signal dominates; cross-session evidence still recorded.
        return "session", session_reasons + cross_reasons
    if cross_reasons:
        return "cross_session", cross_reasons
    return "none", []


def detect_loop(
    recent: Sequence[Dict[str, Any]],
    cur_norm: str,
    cur_vec: Optional[Sequence[float]],
    cur_ids: Sequence[int],
    cfg: Optional[LoopConfig] = None,
) -> Tuple[str, List[str]]:
    """Convenience wrapper: ``recent`` events carry a ``pool`` key
    (``session`` | ``cross_session``) as tagged by recent_events()."""
    same = [e for e in recent or () if e.get("pool") == "session"]
    other = [e for e in recent or () if e.get("pool") == "cross_session"]
    return classify(same, other, cur_norm, cur_vec, cur_ids, cfg)


def novelty_stats(
    cur_ids: Sequence[int], recent_union: Sequence[int]
) -> Tuple[int, int]:
    """``(new, seen)`` counts for the current result set against the
    union of recently-surfaced ids."""
    cur = set(cur_ids or ())
    uni = set(recent_union or ())
    return len(cur - uni), len(cur & uni)


def pick_novel(
    candidate_pool: Sequence[Dict[str, Any]],
    recent_union: Sequence[int],
    limit: int,
) -> List[Dict[str, Any]]:
    """Top-ranked pool items NOT in the seen union, capped at ``limit``.
    The pool is already ranked (R.recall_memories output), so order is
    preserved — this is a filter + cap, not a re-rank."""
    uni = set(recent_union or ())
    out: List[Dict[str, Any]] = []
    for m in candidate_pool or ():
        mid = m.get("id") if isinstance(m, dict) else None
        if mid is None or mid in uni:
            continue
        out.append(m)
        if len(out) >= limit:
            break
    return out


def dampen_ranked(
    memories: Sequence[Dict[str, Any]],
    seen_counts: Dict[int, int],
) -> List[Dict[str, Any]]:
    """Opt-in soft re-rank of already-seen hits: rescore by
    ``_rrf_score / (1 + count)`` (count = number of recent events that
    surfaced that id) and re-sort. Deterministic: ties break by id.
    Items without an ``_rrf_score`` score 0 (they sink, ordered by id)."""
    def key(m: Dict[str, Any]) -> Tuple[float, Any]:
        count = seen_counts.get(m.get("id"), 0)
        score = (m.get("_rrf_score") or 0.0) / (1 + count)
        return (-score, m.get("id"))

    return sorted(list(memories or ()), key=key)


# ---------------------------------------------------------------------------
# Thin SQL (cursor-in, provider calls)
# ---------------------------------------------------------------------------

_EVENT_COLS = (
    "id, ts, hermes_session_id, query, query_norm, embedding_json, "
    "memory_ids, loop_kind, loop_reasons, novelty_new, novelty_seen"
)


def recent_events(
    cur: Any,
    session_id: str,
    window: int = DEFAULT_WINDOW,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    other_sessions: bool = False,
) -> List[Dict[str, Any]]:
    """Fetch recent recall events.

    Default: the current session's events (the "stuck loop" pool).
    ``other_sessions=True`` fetches events from *other* sessions
    (``hermes_session_id <> %s`` — the recurring-topic pool).
    ``max_age_hours > 0`` bounds the window (``ts > now() -
    make_interval(hours => n)``); ``0`` = unbounded. Then
    ``ORDER BY ts DESC LIMIT window``.
    """
    where = "hermes_session_id <> %s" if other_sessions else "hermes_session_id = %s"
    params: List[Any] = [session_id]
    sql = (
        f"SELECT {_EVENT_COLS} FROM recall_events WHERE {where}"
    )
    if max_age_hours and max_age_hours > 0:
        sql += " AND ts > now() - make_interval(hours => %s)"
        params.append(max_age_hours)
    sql += " ORDER BY ts DESC LIMIT %s"
    params.append(window)
    cur.execute(sql, tuple(params))
    out: List[Dict[str, Any]] = []
    for row in cur.fetchall():
        ev = dict(zip(_EVENT_COLS.split(", "), row))
        ev["pool"] = "cross_session" if other_sessions else "session"
        # Normalize the embedding payload (psycopg2 may hand back JSONB as a
        # str or a decoded list) into a plain list — or None.
        emb = ev.pop("embedding_json", None)
        if isinstance(emb, str):
            try:
                emb = json.loads(emb)
            except (TypeError, ValueError):
                emb = None
        if not isinstance(emb, list):
            emb = None
        ev["embedding"] = emb
        # psycopg2 returns arrays as lists; normalize defensively.
        if not isinstance(ev.get("memory_ids"), list):
            ev["memory_ids"] = list(ev.get("memory_ids") or ())
        if not isinstance(ev.get("loop_reasons"), list):
            ev["loop_reasons"] = list(ev.get("loop_reasons") or ())
        out.append(ev)
    return out


def record_event(
    cur: Any,
    hermes_session_id: str,
    query: str,
    query_norm: str,
    memory_ids: Sequence[int],
    loop_kind: str,
    loop_reasons: Sequence[str],
    novelty_new: int,
    novelty_seen: int,
    embedding: Optional[Sequence[float]] = None,
) -> None:
    """Append one recall event (append-only log; the log is never rewritten)."""
    cur.execute(
        """
        INSERT INTO recall_events
            (hermes_session_id, query, query_norm, embedding_json, memory_ids,
             loop_kind, loop_reasons, novelty_new, novelty_seen)
        VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s);
        """,
        (
            hermes_session_id,
            query,
            query_norm,
            json.dumps(list(embedding)) if embedding else None,
            list(memory_ids or ()),
            loop_kind,
            list(loop_reasons or ()),
            int(novelty_new),
            int(novelty_seen),
        ),
    )
