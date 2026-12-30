"""Conflict / supersession logic — pure, deterministic, no LLM.

Two tiers, both LLM-free:

1. **Explicit supersession** — the agent declares ``supersedes: <id>`` on
   ``mnemosyne_remember``. Hard link: the new row points at the old
   (``supersedes_id``), the old row is marked ``superseded_by_id``.
2. **Auto near-duplicate detection** — the write path already computes a
   local embedding; anything in the store with cosine >= ``NEAR_DUP_FLOOR``
   is flagged as a possible conflict. Flagged, never silently rewritten:
   the gate philosophy (the system flags, the agent decides).

Calibration (measured 2026-12-29 on nomic-embed-text-v1.5):
unrelated pairs score <= ~0.44, topically-related-but-different pairs
score >= ~0.51. Near-duplicates (same topic, differing values) sit
above ~0.75, so the floor is set at 0.78 with an env override.
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

# Below the recall floor (0.48): noise. Between 0.48 and here: related
# but distinct. At/above here: near-duplicate — likely a conflict on a
# detail (different value, date, day, owner...).
NEAR_DUP_FLOOR = float(os.getenv("MNEMOSYNE_NEAR_DUP_FLOOR", "0.78"))

# Max near-dup flags reported per write (keeps responses small).
MAX_NEAR_DUP_FLAGS = 5


def classify_relationship(similarity: float) -> str:
    """Band classification for a query/store cosine similarity."""
    if similarity >= NEAR_DUP_FLOOR:
        return "near_duplicate"
    return "distinct"


def find_near_duplicates(
    query_vector: List[float],
    candidates: List[Tuple[int, List[float]]],
    floor: float = NEAR_DUP_FLOOR,
    exclude_id: int | None = None,
    max_flags: int = MAX_NEAR_DUP_FLAGS,
) -> List[Dict[str, float]]:
    """Scan candidate (id, vector) pairs; return those >= ``floor``.

    Pure: no DB, no model. Returns ``[{"id": int, "similarity": float}]``
    sorted by similarity descending, id ascending on ties, capped at
    ``max_flags``.
    """
    from .embeddings import cosine_similarity

    hits: List[Tuple[int, float]] = []
    for mid, vec in candidates:
        if exclude_id is not None and mid == exclude_id:
            continue
        sim = cosine_similarity(query_vector, vec)
        if sim >= floor:
            hits.append((mid, sim))
    hits.sort(key=lambda t: (-t[1], t[0]))
    return [{"id": mid, "similarity": round(sim, 4)} for mid, sim in hits[:max_flags]]


def supersession_pair(new_id: int, old_id: int) -> Dict[str, int]:
    """The two UPDATE payloads for an explicit supersession link."""
    return {"new_id": new_id, "old_id": old_id, "supersedes_id": old_id,
            "superseded_by_id": new_id}


__all__ = [
    "NEAR_DUP_FLOOR",
    "MAX_NEAR_DUP_FLAGS",
    "classify_relationship",
    "find_near_duplicates",
    "supersession_pair",
]
