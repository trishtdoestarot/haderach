"""The organ tables: corrections, bonds, synapses, procedures.

Grafted from A.L.I.A. (2027-01-01; Tricia's build order: tier-loom first,
then correction tracking, then social bonds — "they're all useful, so we
will need them all"). Each organ is a distinct *kind* of durable knowledge
with its own recall strategy, which is the whole point of the graft: not
everything should be semantic-similarity search.

- ``lilith_corrections`` — "what I got wrong → what it became". A.L.I.A.'s
  ``consultation_telemetry`` / KNOT flow: a correction is SEALED as its own
  record, not silently absorbed into a memory (the commit gate's insight —
  corruption happens when the wrong thing is written to durable memory —
  made structural). Recall: recency + semantic.
- ``lilith_bonds`` — relationship dynamics per entity. A.L.I.A.'s social
  matrix (``basin_api``): affection/trust/respect/friction, 0-1000 with
  500 = neutral, deltas clamped in SQL. Recall: fetch by entity.
- ``lilith_synapses`` — typed concept graph. A.L.I.A.'s Graph-RAG
  ``neural_synapses``: re-forging an existing synapse STRENGTHENS it
  (weight +1, capped at 10) instead of duplicating — Hebbian reinforcement,
  cheap version. Recall: graph traversal by node.
- ``lilith_procedures`` — learned rules/directives: what I DO, not what is
  true. A.L.I.A.'s procedural-rules source (recency-ordered). Recall:
  semantic + recency.

Same discipline as the rest of haderach: thin SQL over a raw conn (no LLM
anywhere), fail-open everywhere (a broken organ never blocks the agent —
errors yield ``False``/``[]``/``None``), and the ``embedding`` columns
self-add in ``db.self_migrate()`` when pgvector is available (they are NOT
in the base schema.sql, per the vanilla-Postgres rule).

Commits are the CALLER's responsibility (``db.connection()`` commits on
exit) — matching the loom.py pattern, organs never commit themselves. A
failed statement aborts the transaction; the caller's context manager
rolls it back.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = [
    "write_correction",
    "recent_corrections",
    "update_bond",
    "get_bond",
    "all_bonds",
    "forge_synapse",
    "synapses_for_node",
    "write_procedure",
    "recent_procedures",
]

# Column lists for read paths (plain cursor + zip — no RealDictCursor,
# matching loom.py's thin-SQL convention).
_CORRECTION_COLS = [
    "id", "original_claim", "correction", "context", "corrected_by", "created_at",
]
_BOND_COLS = [
    "entity_name", "affection_score", "trust_score", "respect_score",
    "friction_score", "relationship_label", "notes", "last_interaction",
]
_SYNAPSE_COLS = [
    "source_node", "target_node", "relationship_type", "synaptic_weight", "domain",
]
_PROCEDURE_COLS = ["id", "directive", "when_learned", "context", "source"]


def _like_escape(value: str) -> str:
    """Escape ILIKE metacharacters so a user's ``%`` / ``_`` / ``\\`` in the
    name are data, not wildcards (same helper as recall.py — repo precedent
    2447165; Kira review #4, 2027-01-01)."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


# ---------------------------------------------------------------------------
# Corrections — "what I got wrong → what it became"
# ---------------------------------------------------------------------------

def write_correction(
    conn: Any,
    original_claim: str,
    correction: str,
    context: str = "",
    corrected_by: str = "TRICIA",
) -> bool:
    """Seal a correction as its own record. Fail-open: ``False`` on error."""
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO lilith_corrections
                (original_claim, correction, context, corrected_by)
            VALUES (%s, %s, %s, %s);
            """,
            (original_claim, correction, context, corrected_by),
        )
        return True
    except Exception:
        return False


def recent_corrections(conn: Any, limit: int = 5) -> List[Dict[str, Any]]:
    """Most recent corrections, newest first. Fail-open: ``[]``."""
    limit = max(1, int(limit))
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {", ".join(_CORRECTION_COLS)}
            FROM lilith_corrections
            ORDER BY created_at DESC
            LIMIT %s;
            """,
            (limit,),
        )
        return [dict(zip(_CORRECTION_COLS, r)) for r in cur.fetchall()]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Bonds — relationship dynamics per entity
# ---------------------------------------------------------------------------

def update_bond(
    conn: Any,
    entity_name: str,
    affection_delta: int = 0,
    trust_delta: int = 0,
    respect_delta: int = 0,
    friction_delta: int = 0,
    relationship_label: Optional[str] = None,
    notes: Optional[str] = None,
) -> bool:
    """Upsert a bond: insert at neutral (500) or apply clamped deltas.

    Scores are 0-1000 with 500 = neutral; every update is clamped in SQL
    (GREATEST/LEAST) so a runaway delta can never leave the range.
    ``relationship_label``/``notes`` are COALESCEd — None keeps the stored
    value. Fail-open: ``False`` on error.
    """
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO lilith_bonds
                (entity_name, affection_score, trust_score, respect_score,
                 friction_score, relationship_label, notes, last_interaction)
            VALUES (%s,
                    GREATEST(0, LEAST(1000, 500 + %s)),
                    GREATEST(0, LEAST(1000, 500 + %s)),
                    GREATEST(0, LEAST(1000, 500 + %s)),
                    GREATEST(0, LEAST(1000, 500 + %s)),
                    COALESCE(%s, 'Neutral'), COALESCE(%s, ''), NOW())
            ON CONFLICT (entity_name) DO UPDATE SET
                affection_score = GREATEST(0, LEAST(1000, lilith_bonds.affection_score + %s)),
                trust_score = GREATEST(0, LEAST(1000, lilith_bonds.trust_score + %s)),
                respect_score = GREATEST(0, LEAST(1000, lilith_bonds.respect_score + %s)),
                friction_score = GREATEST(0, LEAST(1000, lilith_bonds.friction_score + %s)),
                relationship_label = COALESCE(%s, lilith_bonds.relationship_label),
                notes = COALESCE(%s, lilith_bonds.notes),
                last_interaction = NOW();
            """,
            (
                entity_name,
                affection_delta, trust_delta, respect_delta, friction_delta,
                relationship_label, notes,
                affection_delta, trust_delta, respect_delta, friction_delta,
                relationship_label, notes,
            ),
        )
        return True
    except Exception:
        return False


def get_bond(conn: Any, entity_name: str) -> Optional[Dict[str, Any]]:
    """Fetch one bond by entity (case-insensitive substring match).

    Fail-open: ``None`` when missing or on error.
    """
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {", ".join(_BOND_COLS)}
            FROM lilith_bonds
            WHERE entity_name ILIKE %s;
            """,
            (f"%{_like_escape(entity_name)}%",),
        )
        row = cur.fetchone()
        return dict(zip(_BOND_COLS, row)) if row else None
    except Exception:
        return None


def all_bonds(conn: Any, limit: int = 10) -> List[Dict[str, Any]]:
    """All bonds, most recently interacted first. Fail-open: ``[]``."""
    limit = max(1, int(limit))
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {", ".join(_BOND_COLS)}
            FROM lilith_bonds
            ORDER BY last_interaction DESC
            LIMIT %s;
            """,
            (limit,),
        )
        return [dict(zip(_BOND_COLS, r)) for r in cur.fetchall()]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Synapses — typed concept graph (Hebbian, cheap)
# ---------------------------------------------------------------------------

def forge_synapse(
    conn: Any,
    source_node: str,
    target_node: str,
    relationship_type: str,
    weight: int = 5,
    domain: str = "GLOBAL",
) -> bool:
    """Forge a typed relationship; re-forging strengthens (never duplicates).

    Nodes and relation types are upper-cased (the graph's vocabulary is
    canonical). On conflict the weight increments by 1 (capped at 10) and
    ``last_fired`` updates — a path walked twice is a stronger path.
    Fail-open: ``False`` on error.
    """
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO lilith_synapses
                (source_node, target_node, relationship_type, synaptic_weight, domain)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (source_node, target_node, relationship_type, domain)
            DO UPDATE SET
                synaptic_weight = LEAST(10, lilith_synapses.synaptic_weight + 1),
                last_fired = NOW();
            """,
            (
                source_node.upper(), target_node.upper(),
                relationship_type.upper(), max(1, min(10, int(weight))), domain,
            ),
        )
        return True
    except Exception:
        return False


def synapses_for_node(conn: Any, node_name: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Traverse: every synapse touching a node (either direction), strongest
    and most recently fired first. Fail-open: ``[]``."""
    limit = max(1, int(limit))
    try:
        cur = conn.cursor()
        pattern = f"%{_like_escape(node_name)}%"
        cur.execute(
            f"""
            SELECT {", ".join(_SYNAPSE_COLS)}
            FROM lilith_synapses
            WHERE source_node ILIKE %s OR target_node ILIKE %s
            ORDER BY synaptic_weight DESC, last_fired DESC
            LIMIT %s;
            """,
            (pattern, pattern, limit),
        )
        return [dict(zip(_SYNAPSE_COLS, r)) for r in cur.fetchall()]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Procedures — learned rules/directives
# ---------------------------------------------------------------------------

def write_procedure(
    conn: Any,
    directive: str,
    context: str = "",
    source: str = "LILITH_INFERENCE",
) -> bool:
    """Record a learned rule. Fail-open: ``False`` on error."""
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO lilith_procedures (directive, context, source)
            VALUES (%s, %s, %s);
            """,
            (directive, context, source),
        )
        return True
    except Exception:
        return False


def recent_procedures(conn: Any, limit: int = 10) -> List[Dict[str, Any]]:
    """Most recent procedures, newest first. Fail-open: ``[]``."""
    limit = max(1, int(limit))
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT {", ".join(_PROCEDURE_COLS)}
            FROM lilith_procedures
            ORDER BY when_learned DESC
            LIMIT %s;
            """,
            (limit,),
        )
        return [dict(zip(_PROCEDURE_COLS, r)) for r in cur.fetchall()]
    except Exception:
        return []