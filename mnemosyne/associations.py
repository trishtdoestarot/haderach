"""Associative plasticity — activation-based reinforcement over the memory graph.

Hebbian in spirit, deterministic in practice:

- An **activation** is a memory pair being co-activated by use:
  returned together in one ``mnemosyne_recall`` (co-relevant to the same
  query) or traversed by ``mnemosyne_associate`` (the agent walked the
  path).
- Each pair's activation count is stored in the ``associations`` table —
  durable in Postgres across restarts. It is a **derived learning state**,
  not memory content: ``memories``/``chunks`` stay append-only and are
  never touched by reinforcement.
- The weight is a pure function of the count, computed at read time:
  ``weight(k) = 1 - exp(-k / TAU)`` — monotone, saturating in [0, 1),
  no float drift from incremental updates, no clock dependence.

What consumes the weight:

- ``mnemosyne_associate`` re-ranks candidates by ``sim + BETA * weight`` —
  a reinforced path can outrank a weaker-but-fresher similarity hit.
- ``mnemosyne_recall`` annotates reinforced pairs among returned results.
- ``mnemosyne_state`` reports the most reinforced associations.

LLM-free, stdlib only. Disable with ``MNEMOSYNE_ASSOC=false`` (or
``off``/``0``); tune with ``MNEMOSYNE_ASSOC_TAU`` (saturation, default 5)
and ``MNEMOSYNE_ASSOC_BETA`` (reinforcement weight, default 0.5).
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Sequence, Tuple

DEFAULT_TAU = 5.0   # saturation constant (activations before w≈0.63)
DEFAULT_BETA = 0.5  # weight of the reinforcement term in associate scoring


def enabled() -> bool:
    """Env override: MNEMOSYNE_ASSOC=false disables plasticity entirely."""
    return os.getenv("MNEMOSYNE_ASSOC", "auto").strip().lower() not in (
        "false",
        "off",
        "0",
    )


def tau() -> float:
    try:
        return max(0.1, float(os.getenv("MNEMOSYNE_ASSOC_TAU", DEFAULT_TAU)))
    except (TypeError, ValueError):
        return DEFAULT_TAU


def beta() -> float:
    try:
        return max(0.0, float(os.getenv("MNEMOSYNE_ASSOC_BETA", DEFAULT_BETA)))
    except (TypeError, ValueError):
        return DEFAULT_BETA


def normalize_pair(a: int, b: int) -> Tuple[int, int]:
    """Canonical undirected pair (a < b). Self-pairs are invalid."""
    a, b = int(a), int(b)
    if a == b:
        raise ValueError("association pair must be two distinct memories")
    return (a, b) if a < b else (b, a)


def coactivation_pairs(ids: Sequence[int]) -> List[Tuple[int, int]]:
    """All distinct unordered pairs within one co-activated set.

    A recall that returns [1, 2, 3] is a co-activation event for the
    pairs (1,2), (1,3), (2,3) — each was relevant to the same query.
    """
    uniq = sorted(set(int(i) for i in ids))
    return [
        (uniq[i], uniq[j])
        for i in range(len(uniq))
        for j in range(i + 1, len(uniq))
    ]


def weight(k: int, tau: float = DEFAULT_TAU) -> float:
    """Saturating Hebbian weight: monotone in k, bounded in [0, 1).

    k=1 → ~0.18, k=5 → ~0.63, k=10 → ~0.86, k=20 → ~0.98.
    """
    if k <= 0:
        return 0.0
    return 1.0 - math.exp(-k / tau)


def fused_score(
    sim: float,
    k: int,
    tau: float = DEFAULT_TAU,
    b: float = DEFAULT_BETA,
) -> float:
    """Associate ranking score: similarity + reinforcement term.

    With defaults, 20 co-activations add ~0.49 — enough to lift a 0.55
    similarity hit above a fresh 0.70 hit. Paths that are used become
    easier to follow; that is the learning.
    """
    return sim + b * weight(k, tau)


def record_activations(
    cur, pairs: Sequence[Tuple[int, int]], source: str
) -> int:
    """Upsert activation counts for the given pairs. Returns unique pairs touched.

    Batched: N pairs cost a single round-trip (one INSERT...SELECT over a
    VALUES list) instead of N. Reversed duplicates within one call — e.g.
    (9, 3) and (3, 9) — canonicalize and collapse to a single row, so they
    increment exactly once.

    ``source`` is the provenance of the last reinforcement
    (``recall`` | ``associate``) — the same gate philosophy applied to
    learning state: you can see why a path got stronger.
    """
    uniq: List[Tuple[int, int]] = []
    seen = set()
    for a, b in pairs:
        a, b = normalize_pair(a, b)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        uniq.append((a, b))
    if not uniq:
        return 0
    values_sql = ", ".join(["(%s, %s)"] * len(uniq))
    params: List[Any] = [source]
    for a, b in uniq:
        params.extend([a, b])
    cur.execute(
        (
            "INSERT INTO associations (a, b, activations, last_source) "
            "SELECT t.a, t.b, 1, %s "
            f"FROM (VALUES {values_sql}) AS t(a, b) "
            "ON CONFLICT (a, b) DO UPDATE "
            "SET activations = associations.activations + 1, "
            "    last_activated_at = now(), "
            "    last_source = EXCLUDED.last_source;"
        ),
        tuple(params),
    )
    return len(uniq)


def load_weights(cur, ids: Sequence[int]) -> Dict[Tuple[int, int], int]:
    """Activation counts for pairs among ``ids`` (absent pairs → missing)."""
    uniq = sorted(set(int(i) for i in ids))
    if len(uniq) < 2:
        return {}
    cur.execute(
        "SELECT a, b, activations FROM associations "
        "WHERE a = ANY(%s) AND b = ANY(%s);",
        (uniq, uniq),
    )
    return {(row[0], row[1]): row[2] for row in cur.fetchall()}


def top_associations(cur, limit: int = 5) -> List[Dict[str, Any]]:
    """Most reinforced association pairs, with topics for readability."""
    cur.execute(
        """
        SELECT as_.a, as_.b, as_.activations, as_.last_source,
               m1.topic, m2.topic
        FROM associations as_
        JOIN memories m1 ON m1.id = as_.a
        JOIN memories m2 ON m2.id = as_.b
        ORDER BY as_.activations DESC, as_.a ASC, as_.b ASC
        LIMIT %s;
        """,
        (int(limit),),
    )
    return [
        {
            "a": r[0],
            "b": r[1],
            "activations": r[2],
            "last_source": r[3],
            "topic_a": r[4],
            "topic_b": r[5],
        }
        for r in cur.fetchall()
    ]


__all__ = [
    "DEFAULT_BETA",
    "DEFAULT_TAU",
    "beta",
    "coactivation_pairs",
    "enabled",
    "fused_score",
    "load_weights",
    "normalize_pair",
    "record_activations",
    "tau",
    "top_associations",
    "weight",
]
