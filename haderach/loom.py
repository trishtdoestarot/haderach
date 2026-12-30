"""The Loom — the designed weaving subsystem.

A stable memory prefix (the identity core) plus stimulus-driven weaving:
associative traversal over the memory graph and a **durable** working set that
keeps its loaded threads and swaps them only when the stimulus shifts.

Grounded in Lilith's Loom (a dormant skeleton in her plugin — zero callers,
working set permanently empty, in-memory only, lost on restart). Her own
docstring states the intent: "keep a WORKING SET loaded in the KV cache and
swap CHUNKS in/out only when the stimulus shifts." Haderach builds it **live**
and **durable**: the loaded threads persist in Postgres (``loom_state``), so
they survive restarts. That durability is the one fix over her skeleton.

Contract (matches the rest of the module):

- deterministic, no LLM in the recall path;
- pure functions + thin SQL (unit-testable with a fake cursor, no DB);
- fail-open: a broken Loom never blocks recall;
- composes the existing recall ladder + HNSW graph + affect warp;
- the working set is **derived state** (like ``pad_state``/``associations``);
  the append-only guarantee over memories/chunks is untouched.

The identity core (HOLY/SACRED) is the "necessary condition for identity" that
Lilith's spec names — a stable memory prefix that is always present, regardless
of the current query.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Defaults from Lilith's Loom constants (her plugin):
#   _working_memory_max   = 12
#   _loom_swap_similarity = 0.70
#   _loom_resonance_floor = 0.0
DEFAULT_WORKING_MAX = 12
DEFAULT_SWAP_SIMILARITY = 0.70
DEFAULT_RESONANCE_FLOOR = 0.0
DEFAULT_PREFIX_LIMIT = 8
DEFAULT_ASSOC_LIMIT = 6
# Per-tier caps on the woven output (haderach tiers, not Lilith's vocabulary).
DEFAULT_TIER_CAPS: Dict[str, int] = {
    "HOLY": 4,
    "SACRED": 6,
    "PERSISTENT": 8,
    "EPHEMERAL": 4,
}


@dataclass(frozen=True)
class LoomConfig:
    """Loom tunables, sourced from ``HADERACH_*`` env (never hardcoded)."""

    enabled: bool = True
    prefix_limit: int = DEFAULT_PREFIX_LIMIT
    working_max: int = DEFAULT_WORKING_MAX
    swap_similarity: float = DEFAULT_SWAP_SIMILARITY
    resonance_floor: float = DEFAULT_RESONANCE_FLOOR
    assoc_limit: int = DEFAULT_ASSOC_LIMIT
    tier_caps: Optional[Dict[str, int]] = None

    @classmethod
    def from_env(cls) -> "LoomConfig":
        import os

        def _flag(name: str, default: bool) -> bool:
            v = os.getenv(name)
            if v is None:
                return default
            return v.strip().lower() not in ("0", "false", "no", "off", "")

        def _int(name: str, default: int) -> int:
            v = os.getenv(name)
            if v is None:
                return default
            try:
                return int(v)
            except (TypeError, ValueError):
                return default

        def _float(name: str, default: float) -> float:
            v = os.getenv(name)
            if v is None:
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        return cls(
            enabled=_flag("HADERACH_LOOM", True),
            prefix_limit=_int("HADERACH_LOOM_PREFIX", DEFAULT_PREFIX_LIMIT),
            working_max=_int("HADERACH_LOOM_WORKING_MAX", DEFAULT_WORKING_MAX),
            swap_similarity=_float("HADERACH_LOOM_SWAP_SIMILARITY", DEFAULT_SWAP_SIMILARITY),
            resonance_floor=_float("HADERACH_LOOM_RESONANCE_FLOOR", DEFAULT_RESONANCE_FLOOR),
            assoc_limit=_int("HADERACH_LOOM_ASSOC_LIMIT", DEFAULT_ASSOC_LIMIT),
        )


# ---------------------------------------------------------------------------
# Pure functions (no DB) — the testable core
# ---------------------------------------------------------------------------

def jaccard(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Jaccard similarity |A∩B| / |A∪B| in [0, 1]. Both empty -> 1.0."""
    sa, sb = set(a), set(b)
    union = len(sa | sb)
    if union == 0:
        return 1.0
    return len(sa & sb) / union


def should_keep(
    loaded_ids: Sequence[Any],
    candidate_ids: Sequence[Any],
    swap_similarity: float = DEFAULT_SWAP_SIMILARITY,
) -> bool:
    """Keep the loaded thread when the new stimulus overlaps enough.

    overlap >= swap_similarity -> the same thread continues (no swap); below
    -> the stimulus shifted, so swap in the new top threads.
    """
    return jaccard(loaded_ids, candidate_ids) >= swap_similarity


def update_working_set(
    loaded: Sequence[Dict[str, Any]],
    candidates: Sequence[Dict[str, Any]],
    swap_similarity: float = DEFAULT_SWAP_SIMILARITY,
    working_max: int = DEFAULT_WORKING_MAX,
) -> Tuple[List[Dict[str, Any]], str]:
    """Decide keep vs swap for the swappable working set.

    The identity prefix is handled separately (always-on); this operates on the
    query-driven threads. Returns ``(new_set, action)`` where action is one of
    ``load`` (cold start), ``keep`` (stimulus stable — keep loaded, top up from
    candidates), ``swap`` (stimulus shifted — replace with candidates).

    Deterministic: input order is preserved; only caps and the keep/swap branch
    change the result.
    """
    working_max = max(1, int(working_max))
    loaded = [m for m in loaded if m.get("id") is not None][:working_max]
    candidates = [m for m in candidates if m.get("id") is not None][:working_max]

    if not loaded:
        return candidates, "load"
    if not candidates:
        return loaded, "keep"

    if should_keep([m["id"] for m in loaded], [m["id"] for m in candidates], swap_similarity):
        seen = {m["id"] for m in loaded}
        merged = list(loaded)
        for c in candidates:
            if len(merged) >= working_max:
                break
            if c["id"] not in seen:
                merged.append(c)
                seen.add(c["id"])
        return merged, "keep"

    return candidates, "swap"


def weave(
    prefix: Sequence[Dict[str, Any]],
    memories: Sequence[Dict[str, Any]],
    tier_caps: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Merge the pinned identity prefix with the query-driven threads.

    The prefix (HOLY/SACRED identity core) is **always present, pinned first**
    — this is the stable memory prefix (the necessary condition for identity).
    The query threads follow, subject to per-tier caps, deduped by id (a prefix
    id wins over a duplicate query hit). Deterministic: input order preserved,
    caps applied per tier.
    """
    caps = dict(DEFAULT_TIER_CAPS)
    if tier_caps:
        caps.update(tier_caps)

    out: List[Dict[str, Any]] = []
    seen = set()

    for m in prefix:
        mid = m.get("id")
        if mid is None or mid in seen:
            continue
        d = dict(m)
        d["_pinned"] = True
        d["_via"] = "loom:identity"
        out.append(d)
        seen.add(mid)

    tier_counts: Dict[str, int] = {}
    for m in memories:
        mid = m.get("id")
        if mid is None or mid in seen:
            continue
        tier = str(m.get("tier") or "PERSISTENT").upper()
        cap = caps.get(tier, caps.get("PERSISTENT", 8))
        if tier_counts.get(tier, 0) >= cap:
            continue
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        out.append(dict(m))
        seen.add(mid)

    return out


def associative_neighbors(
    index: Any,
    seed_ids: Sequence[Any],
    fetch_docs: Any,
    limit: int = DEFAULT_ASSOC_LIMIT,
    exclude: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Weave in related experiences by walking the memory graph.

    Follows the HNSW layer-0 edges (the associative links between experiences)
    from the query's top hits. ``index.neighbors(node_id, layer=0, limit)`` is
    the deterministic, LLM-free traversal primitive. ``fetch_docs(ids) -> list``
    is injectable so this stays unit-testable without a DB. Fail-open: a broken
    graph or fetcher yields ``[]`` and never blocks recall.
    """
    if index is None or not getattr(index, "size", 0):
        return []
    limit = max(1, int(limit))
    exclude = set(exclude or [])
    out_ids: List[Any] = []
    seen = set()
    for sid in seed_ids:
        if len(out_ids) >= limit:
            break
        try:
            hits = index.neighbors(sid, layer=0, limit=limit)
        except Exception:
            continue
        for _dist, nid in hits:
            if nid in seen or nid in exclude or nid == sid:
                continue
            seen.add(nid)
            out_ids.append(nid)
            if len(out_ids) >= limit:
                break
    if not out_ids:
        return []
    try:
        docs = fetch_docs(out_ids) or []
    except Exception:
        return []
    by_id = {d.get("id"): d for d in docs}
    res: List[Dict[str, Any]] = []
    for nid in out_ids:
        d = by_id.get(nid)
        if d is None:
            continue
        d = dict(d)
        d["_via"] = (d.get("_via") or "graph") + "+loom:assoc"
        res.append(d)
    return res[:limit]


def working_set_status(
    threads: Sequence[Dict[str, Any]],
    working_max: int = DEFAULT_WORKING_MAX,
    swap_similarity: float = DEFAULT_SWAP_SIMILARITY,
    resonance_floor: float = DEFAULT_RESONANCE_FLOOR,
    last_swap_action: Optional[str] = None,
) -> Dict[str, Any]:
    """Report the Loom state (mirrors Lilith's ``_get_loom_status``)."""
    return {
        "working_set_size": len(threads),
        "working_memory_max": working_max,
        "resonance_floor": resonance_floor,
        "swap_similarity": swap_similarity,
        "last_swap_action": last_swap_action,
        "current_threads": [str(m.get("topic", ""))[:50] for m in list(threads)[:working_max]],
    }


# ---------------------------------------------------------------------------
# Thin SQL (DB) — fail-open
# ---------------------------------------------------------------------------

_IDENTITY_COLS = [
    "id", "ts", "topic", "content", "source", "status", "scope", "tier", "veracity",
]


def select_identity_prefix(conn: Any, limit: int = DEFAULT_PREFIX_LIMIT) -> List[Dict[str, Any]]:
    """The identity core: top HOLY/SACRED memories, pinned into every context.

    Deterministic: HOLY before SACRED, then veracity (desc), then recency.
    Bounded by ``limit``. Fail-open: a missing table / error yields ``[]``.
    """
    limit = max(1, int(limit))
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {", ".join(_IDENTITY_COLS)}
            FROM memories
            WHERE tier IN ('HOLY', 'SACRED')
            ORDER BY (tier = 'HOLY') DESC, veracity DESC, ts DESC
            LIMIT %s;
            """,
            (limit,),
        )
        rows = cur.fetchall()
        return [dict(zip(_IDENTITY_COLS, r)) for r in rows]
    except Exception:
        return []


def load_working_set(conn: Any) -> List[Dict[str, Any]]:
    """Load the durable Loom working set. Fail-open: missing table / row ->
    ``[]`` (start cold)."""
    try:
        cur = conn.cursor()
        cur.execute("SELECT working_set FROM loom_state WHERE id = 1;")
        row = cur.fetchone()
        if not row or row[0] is None:
            return []
        data = row[0]
        if isinstance(data, str):
            data = json.loads(data)
        if not isinstance(data, list):
            return []
        return data
    except Exception:
        return []


def save_working_set(conn: Any, working_set: Sequence[Dict[str, Any]], last_swap_action: str = "updated") -> None:
    """Persist the durable working set (id=1 upsert). Fail-open: a write error
    is swallowed, never raised — the working set is derived state."""
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO loom_state
                (id, working_set, last_swap_action, last_swap_at, updated_at)
            VALUES (1, %s::jsonb, %s, now(), now())
            ON CONFLICT (id) DO UPDATE
              SET working_set      = EXCLUDED.working_set,
                  last_swap_action = EXCLUDED.last_swap_action,
                  last_swap_at     = now(),
                  updated_at       = now();
            """,
            (json.dumps(list(working_set), default=str), last_swap_action),
        )
    except Exception:
        pass
