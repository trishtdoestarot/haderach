"""Agent-to-agent migration: export / import of the portable memory payload.

The payload is the *portable* part of a Haderach store — the durable,
provenance-gated memories plus their governance links and learned
associations. What is NOT portable by default:

  - sessions/chunks: the originating agent's transcript archive (its own
    history, not the migrating agent's memory);
  - recall_events: the originating agent's recall-side history;
  - affects/dreams/journals: life-layer tables, opt-in via --with-state.

Fidelity rules (migration is a move, not a re-judgement):

  - veracity is preserved as stored. The commit gate already assigned an
    honest score in the source store; import must not re-score.
  - original timestamps are preserved.
  - provenance fields (source/status/scope/tier) pass through unchanged;
    they were normalized at write time and re-normalizing at import time
    could silently change meaning.
  - id remapping: memories get new ids in the destination; supersedes
    links and association pairs are remapped through the old->new id map.
    Links whose target did not migrate are dropped (reported).
  - idempotent: a memory with the same (topic, content) already in the
    destination is skipped, not duplicated.

Deterministic, no LLM. Fail-open per row: one bad row is reported and
skipped; it never aborts the whole import.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

__all__ = [
    "EXPORT_MARKER",
    "export_payload",
    "import_payload",
    "render_report",
]

EXPORT_MARKER = 1

# memories columns exported in order (id remapped on import; ts preserved).
_MEM_COLS = (
    "id", "ts", "topic", "content", "source", "status", "scope", "tier",
    "veracity", "gate_note", "data", "embedding_json",
    "supersedes_id", "superseded_by_id", "related_near_dups",
)


def _rows(cur, sql: str, params: tuple = ()) -> List[tuple]:
    cur.execute(sql, params)
    return cur.fetchall()


def export_payload(
    conn,
    *,
    with_state: bool = False,
    with_associations: bool = True,
) -> Dict[str, Any]:
    """Build the portable payload from ``conn`` (dict, JSON-serializable)."""
    rows = _rows(cur := conn.cursor(), f"SELECT {', '.join(_MEM_COLS)} FROM memories ORDER BY id;")
    memories: List[Dict[str, Any]] = []
    for row in rows:
        d = dict(zip(_MEM_COLS, row))
        ts = d["ts"]
        d["ts"] = ts.isoformat() if hasattr(ts, "isoformat") else ts
        memories.append(d)

    payload: Dict[str, Any] = {
        "haderach_export": EXPORT_MARKER,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "counts": {"memories": len(memories)},
        "memories": memories,
    }

    if with_associations:
        arows = _rows(cur, "SELECT a, b, activations, last_source FROM associations ORDER BY a, b;")
        payload["associations"] = [
            {"a": a, "b": b, "activations": act, "last_source": src}
            for a, b, act, src in arows
        ]
        payload["counts"]["associations"] = len(arows)

    if with_state:
        pad = _rows(cur, "SELECT valence, arousal, dominance, stress, focus, emergent FROM pad_state WHERE id = 1;")
        loom = _rows(cur, "SELECT working_set, last_swap_action FROM loom_state WHERE id = 1;")
        payload["state"] = {
            "pad_state": {
                "valence": float(pad[0][0]), "arousal": float(pad[0][1]),
                "dominance": float(pad[0][2]), "stress": float(pad[0][3]),
                "focus": float(pad[0][4]), "emergent": pad[0][5],
            } if pad else None,
            "loom_state": {
                "working_set": loom[0][0], "last_swap_action": loom[0][1],
            } if loom else None,
        }

    return payload


def _parse_ts(value: Any) -> Optional[str]:
    """Accept ISO strings (export format) or None; passthrough for Postgres."""
    if value is None or isinstance(value, str):
        return value
    return value.isoformat()


def import_payload(conn, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Import an export payload into ``conn``. Returns a report dict.

    Fidelity: veracity/ts/provenance preserved; ids remapped; links and
    associations re-linked through the id map; duplicates skipped.
    """
    if not isinstance(payload, dict) or payload.get("haderach_export") != EXPORT_MARKER:
        raise ValueError("not a haderach export payload (missing haderach_export marker)")

    cur = conn.cursor()
    report: Dict[str, Any] = {
        "inserted": 0, "skipped_existing": 0, "skipped_invalid": 0,
        "links_relinked": 0, "links_dropped": 0,
        "associations_inserted": 0, "associations_skipped": 0,
        "state_imported": False,
    }
    id_map: Dict[int, int] = {}

    for m in payload.get("memories", []):
        try:
            topic = str(m["topic"])
            content = str(m["content"])
        except (KeyError, TypeError):
            report["skipped_invalid"] += 1
            continue

        # Idempotency: same (topic, content) already here -> skip.
        cur.execute(
            "SELECT 1 FROM memories WHERE topic = %s AND content = %s LIMIT 1;",
            (topic, content),
        )
        if cur.fetchone():
            # Map the old id onto the existing row so links still re-link.
            old_id = m.get("id")
            if isinstance(old_id, int):
                cur.execute("SELECT id, related_near_dups FROM memories WHERE topic = %s AND content = %s LIMIT 1;",
                            (topic, content))
                row = cur.fetchone()
                if row:
                    existing_id = int(row[0])
                    id_map[old_id] = existing_id
                    # Fidelity: don't lose near-dup links carried by a
                    # duplicate row — merge its remapped list into the
                    # surviving row (dedup, order-preserving, no self-refs).
                    remapped = [id_map[v] for v in (m.get("related_near_dups") or [])
                                if isinstance(v, int) and v in id_map
                                and id_map[v] != existing_id]
                    existing_list = list(row[1]) if row[1] else []
                    merged = list(dict.fromkeys(existing_list + remapped))
                    if merged != existing_list:
                        cur.execute(
                            "UPDATE memories SET related_near_dups = %s WHERE id = %s;",
                            (merged, existing_id),
                        )
                        report["links_relinked"] += 1
            report["skipped_existing"] += 1
            continue

        cur.execute(
            "INSERT INTO memories (ts, topic, content, source, status, scope, tier,"
            " veracity, gate_note, data, embedding_json)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING id;",
            (
                _parse_ts(m.get("ts")), topic, content,
                str(m.get("source", "UNKNOWN")), str(m.get("status", "UNCERTAIN")),
                str(m.get("scope", "SESSION")), str(m.get("tier", "PERSISTENT")),
                int(m.get("veracity", 50)), str(m.get("gate_note", "") or ""),
                json.dumps(m.get("data") or {}),
                json.dumps(m.get("embedding_json")) if m.get("embedding_json") is not None else None,
            ),
        )
        new_id = int(cur.fetchone()[0])
        old_id = m.get("id")
        if isinstance(old_id, int):
            id_map[old_id] = new_id
        report["inserted"] += 1

    # Second pass: resolve supersession links and near-dup lists through the
    # complete id map. Forward references (target imports later) resolve here.
    for m in payload.get("memories", []):
        old_id = m.get("id")
        if not isinstance(old_id, int) or old_id not in id_map:
            continue
        new_id = id_map[old_id]
        for col in ("supersedes_id", "superseded_by_id"):
            v = m.get(col)
            if not isinstance(v, int):
                continue
            if v in id_map:
                cur.execute(f"UPDATE memories SET {col} = %s WHERE id = %s;",
                            (id_map[v], new_id))
                report["links_relinked"] += 1
            else:
                report["links_dropped"] += 1
        dups = [id_map[v] for v in (m.get("related_near_dups") or [])
                if isinstance(v, int) and v in id_map]
        if dups:
            # Union, not replace: the row may already carry links (e.g. a
            # duplicate's list merged in at skip time) — never overwrite.
            cur.execute("SELECT related_near_dups FROM memories WHERE id = %s;",
                        (new_id,))
            row = cur.fetchone()
            current = list(row[0]) if row and row[0] else []
            merged = list(dict.fromkeys(current + dups))
            if merged != current:
                cur.execute("UPDATE memories SET related_near_dups = %s WHERE id = %s;",
                            (merged, new_id))
            report["links_relinked"] += 1

    # Associations: remap pairs through the id map, normalize a < b.
    for a_row in payload.get("associations", []):
        a, b = a_row.get("a"), a_row.get("b")
        if not (isinstance(a, int) and isinstance(b, int)):
            report["associations_skipped"] += 1
            continue
        if a not in id_map or b not in id_map:
            report["associations_skipped"] += 1
            continue
        na, nb = sorted((id_map[a], id_map[b]))
        if na == nb:
            report["associations_skipped"] += 1
            continue
        cur.execute(
            "INSERT INTO associations (a, b, activations, last_source)"
            " VALUES (%s, %s, %s, %s) ON CONFLICT (a, b) DO NOTHING;",
            (na, nb, int(a_row.get("activations", 1)),
             str(a_row.get("last_source", "recall"))),
        )
        rowcount = getattr(cur, "rowcount", 1)
        if rowcount and rowcount > 0:
            report["associations_inserted"] += 1
        else:
            report["associations_skipped"] += 1

    # Optional derived state (single rows).
    state = payload.get("state") or {}
    if state.get("pad_state"):
        p = state["pad_state"]
        cur.execute(
            "INSERT INTO pad_state (id, valence, arousal, dominance, stress, focus, emergent)"
            " VALUES (1, %s, %s, %s, %s, %s, %s)"
            " ON CONFLICT (id) DO UPDATE SET valence = EXCLUDED.valence,"
            " arousal = EXCLUDED.arousal, dominance = EXCLUDED.dominance,"
            " stress = EXCLUDED.stress, focus = EXCLUDED.focus,"
            " emergent = EXCLUDED.emergent, updated_at = now();",
            (float(p["valence"]), float(p["arousal"]), float(p["dominance"]),
             float(p["stress"]), float(p["focus"]), str(p.get("emergent", "curiosity"))),
        )
        report["state_imported"] = True
    if state.get("loom_state"):
        lo = state["loom_state"]
        cur.execute(
            "INSERT INTO loom_state (id, working_set, last_swap_action)"
            " VALUES (1, %s, %s) ON CONFLICT (id) DO UPDATE SET"
            " working_set = EXCLUDED.working_set,"
            " last_swap_action = EXCLUDED.last_swap_action, updated_at = now();",
            (json.dumps(lo.get("working_set") or []),
             str(lo.get("last_swap_action", "load"))),
        )
        report["state_imported"] = True

    return report


def render_report(report: Dict[str, Any]) -> str:
    """Human-readable import report (pure)."""
    lines = [
        f"import complete: {report['inserted']} memory(ies) inserted, "
        f"{report['skipped_existing']} already present, "
        f"{report['skipped_invalid']} invalid row(s) skipped",
        f"  supersession links: {report['links_relinked']} re-linked, "
        f"{report['links_dropped']} dropped (target not in payload)",
        f"  associations: {report['associations_inserted']} inserted, "
        f"{report['associations_skipped']} skipped",
    ]
    if report.get("state_imported"):
        lines.append("  derived state (pad_state/loom_state): imported")
    return "\n".join(lines)
