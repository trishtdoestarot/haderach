"""Recall over the Mnemosyne store — deterministic, no LLM.

Three layers, all combinable:

1. **Text** — ILIKE on topic+content, ranked by gate veracity.
   Always available (vanilla Postgres).
2. **Semantic** — local embedding (Phase 2, fastembed/CPU) of the query
   vs. stored ``embedding_json`` vectors. Two backends:
   - pgvector SQL (`embedding <=> query`) when the extension + column
     exist (indexed; production, e.g. Lilith's box)
   - Python cosine over ``embedding_json`` on vanilla Postgres
     (portable; fine at personal-corpus scale)
3. **Hybrid** — reciprocal rank fusion (RRF) of the two ranked lists.
   Deterministic: same inputs, same ranking, no model in the loop at
   recall time (the embedding model is a local encoder, not a generator).

The semantic tier has three backends, in preference order:

- pgvector SQL (`embedding <=> query`) when the extension + column exist
  (indexed; production, e.g. Lilith's box)
- **HNSW** — the navigable memory graph (``mnemosyne.hnsw``), pure-Python
  ANN over the JSONB embeddings. The layer-0 edges ARE the associative
  links between experiences; ``neighbors()`` is the deterministic
  association/reflection primitive. This is this system's original design
  choice.
- brute-force Python cosine over ``embedding_json`` — exact reference,
  always available, fine at personal-corpus scale

Every result carries ``_via`` (text / vector / both) and ``_rrf_score``
so the agent can see WHY something was recalled — data fidelity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .embeddings import DEFAULT_COSINE_FLOOR, cosine_similarity

_MEM_COLS = [
    "id", "ts", "topic", "content",
    "source", "status", "scope", "tier", "veracity",
    "supersedes_id", "superseded_by_id", "related_near_dups",
]
# Public alias (provider builds SELECT lists).
MEM_COLS = _MEM_COLS

# RRF constant (Cormack et al. 2009); larger k = flatter rank weighting.
RRF_K = 60


def _rows_to_dicts(rows, cols) -> List[Dict[str, Any]]:
    return [dict(zip(cols, row)) for row in rows]


def _like_escape(value: str) -> str:
    """Escape ILIKE metacharacters so a query matches them literally —
    a user's ``%`` / ``_`` / ``\\`` in the query are data, not wildcards."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _like_pattern(value: str) -> str:
    """A case-insensitive substring ILIKE pattern for ``value`` (escaped)."""
    return f"%{_like_escape(value)}%"


def recall_memories_text(conn, query: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Text recall across provenance-gated memories, ranked by veracity."""
    cur = conn.cursor()
    like = _like_pattern(query)
    cur.execute(
        f"""
        SELECT {", ".join(_MEM_COLS)}
        FROM memories
        WHERE topic ILIKE %s ESCAPE '\\' OR content ILIKE %s ESCAPE '\\'
        ORDER BY veracity DESC, ts DESC
        LIMIT %s;
        """,
        (like, like, limit),
    )
    return _rows_to_dicts(cur.fetchall(), _MEM_COLS)


def recall_memories_vector_sql(
    conn, query_vector: str, limit: int = 5, cosine_floor: float = DEFAULT_COSINE_FLOOR
) -> List[Dict[str, Any]]:
    """Indexed vector recall (pgvector). ``query_vector`` is a
    '[0.1,0.2,...]' literal. Only hits at or above ``cosine_floor``
    are returned (normalized vectors: cosine = 1 - cosine_distance)."""
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT {", ".join(_MEM_COLS)}
        FROM memories
        WHERE embedding IS NOT NULL
          AND 1 - (embedding <=> %s::vector) >= %s
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
        """,
        (query_vector, cosine_floor, query_vector, limit),
    )
    return _rows_to_dicts(cur.fetchall(), _MEM_COLS)


def recall_memories_cosine(
    conn,
    query_vector: List[float],
    limit: int = 5,
    cosine_floor: float = DEFAULT_COSINE_FLOOR,
) -> List[Dict[str, Any]]:
    """Portable semantic recall: Python cosine over embedding_json.

    Fine at personal-corpus scale (thousands of memories). At larger
    scale, install pgvector and use the indexed path. Hits below
    ``cosine_floor`` are treated as noise and excluded.
    """
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT {", ".join(_MEM_COLS)}, embedding_json
        FROM memories
        WHERE embedding_json IS NOT NULL;
        """
    )
    rows = cur.fetchall()
    scored = []
    for row in rows:
        doc = dict(zip(_MEM_COLS, row[: len(_MEM_COLS)]))
        emb = row[len(_MEM_COLS)]
        sim = cosine_similarity(query_vector, emb)
        if sim >= cosine_floor:
            scored.append((sim, doc))
    scored.sort(key=lambda t: (-t[0], t[1]["id"]))
    return [doc for _, doc in scored[:limit]]


def recall_memories_hnsw(
    index,
    query_vector: List[float],
    fetch_docs,
    limit: int = 5,
    cosine_floor: float = DEFAULT_COSINE_FLOOR,
) -> List[Dict[str, Any]]:
    """Semantic recall over the navigable memory graph (HNSW).

    ``index`` is an ``mnemosyne.hnsw.HnswIndex`` built from the store's
    embeddings; ``fetch_docs(ids) -> list[dict]`` fetches the full rows for
    the candidate ids (kept injectable so this stays unit-testable without
    a DB). Hits below ``cosine_floor`` are treated as noise and excluded
    (normalized vectors: similarity = 1 - cosine_distance).

    Approximate by construction (ANN) — the exact reference remains
    ``recall_memories_cosine``.
    """
    hits = index.search(query_vector, k=limit, ef=max(limit * 4, 32))
    if not hits:
        return []
    # hits are (distance, id) pairs
    docs = fetch_docs([hid for _dist, hid in hits]) or []
    by_id = {d.get("id"): d for d in docs}
    out: List[Dict[str, Any]] = []
    for dist, hid in hits:
        sim = 1.0 - dist
        if sim < cosine_floor:
            continue
        doc = by_id.get(hid)
        if doc is not None:
            out.append(doc)
    return out


def rrf_merge(
    named_lists: Dict[str, List[Dict[str, Any]]],
    limit: int = 10,
    k: int = RRF_K,
) -> List[Dict[str, Any]]:
    """Reciprocal rank fusion over named ranked lists (pure, deterministic).

    score(doc) = sum over lists of 1 / (k + rank), rank 0-based.
    Ties broken by doc id ascending. Each result gains
    ``_rrf_score`` and ``_via`` (e.g. "text+vector").
    """
    scores: Dict[Any, float] = {}
    docs: Dict[Any, Dict[str, Any]] = {}
    via: Dict[Any, List[str]] = {}
    for name, lst in named_lists.items():
        for rank, doc in enumerate(lst):
            key = doc.get("id")
            if key is None:
                continue
            docs[key] = doc
            via.setdefault(key, []).append(name)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for key, score in ordered[:limit]:
        doc = dict(docs[key])
        doc["_rrf_score"] = round(score, 6)
        doc["_via"] = "+".join(sorted(set(via[key])))
        out.append(doc)
    return out


def recall_memories(
    conn,
    query: str,
    embedder: Optional[Any] = None,
    limit: int = 5,
    vector_indexed: bool = False,
    hnsw: Optional[Any] = None,
    fetch_docs: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Hybrid recall entry point.

    - text list always
    - semantic list when ``embedder`` is available, backend in preference
      order: pgvector SQL (``vector_indexed``) -> HNSW graph (``hnsw`` +
      ``fetch_docs``) -> portable brute-force cosine
    - merged via RRF; degrades to text-only when no semantic list exists
    """
    per_list = max(limit * 2, 10)
    lists = {"text": recall_memories_text(conn, query, limit=per_list)}

    if embedder is not None:
        qvec = embedder.embed_one(query)
        if qvec:
            if vector_indexed:
                lists["vector"] = recall_memories_vector_sql(
                    conn, embedder.as_pg_vector(qvec), limit=per_list
                )
            elif hnsw is not None and fetch_docs is not None and hnsw.size:
                lists["vector"] = recall_memories_hnsw(
                    hnsw, qvec, fetch_docs, limit=per_list
                )
            else:
                lists["vector"] = recall_memories_cosine(conn, qvec, limit=per_list)

    if len(lists) == 1:
        return lists["text"][:limit]
    return rrf_merge(lists, limit=limit)


def recall_sessions(conn, limit: int = 10) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, ts, hermes_session_id, chunk_count
        FROM sessions
        ORDER BY ts DESC
        LIMIT %s;
        """,
        (limit,),
    )
    return _rows_to_dicts(cur.fetchall(), ["id", "ts", "hermes_session_id", "chunk_count"])


def recall_transcript_chunks(
    conn, query: str, limit: int = 3, snippet_chars: int = 300
) -> List[Dict[str, Any]]:
    """Auto-rehydration: verbatim transcript chunks matching a query.

    When the curated ``memories`` store has no hit but the conversation
    itself did, this finds the exact words — hash-chained, so the agent
    can cite them with an integrity proof instead of relying on recall
    of a summary. Deterministic ILIKE, no LLM.
    """
    cur = conn.cursor()
    like = _like_pattern(query)
    cur.execute(
        """
        SELECT s.hermes_session_id, c.seq, c.hash, c.content
        FROM chunks c
        JOIN sessions s ON s.id = c.session_id
        WHERE c.content ILIKE %s ESCAPE '\\'
        ORDER BY s.ts DESC, c.seq DESC
        LIMIT %s;
        """,
        (like, limit),
    )
    out = []
    for sid, seq, chash, content in cur.fetchall():
        out.append(
            {
                "session": sid,
                "seq": seq,
                "hash": chash[:16] + "...",
                "snippet": content[:snippet_chars],
            }
        )
    return out


def annotate_supersession(
    memories: List[Dict[str, Any]],
    fetcher,
) -> List[Dict[str, Any]]:
    """Attach human-readable conflict annotations to recall results.

    ``fetcher(memory_id) -> row-dict | None`` (injection keeps this pure
    and unit-testable without a DB). Adds:
    - ``_superseded_by``: {id, topic, ts} when this memory is the OLD side
    - ``_supersedes``: {id, topic, ts} when this memory is the NEW side
    - ``_near_dups``: list of linked near-duplicate ids (unadjudicated)
    """
    cache: Dict[Any, Any] = {}

    def _fetch(mid):
        if mid not in cache:
            try:
                cache[mid] = fetcher(mid)
            except Exception:
                cache[mid] = None
        return cache[mid]

    for m in memories:
        old_link = m.get("superseded_by_id")
        if old_link:
            row = _fetch(old_link)
            if row:
                m["_superseded_by"] = {
                    "id": old_link,
                    "topic": row.get("topic"),
                    "ts": str(row.get("ts")),
                }
        new_link = m.get("supersedes_id")
        if new_link:
            row = _fetch(new_link)
            if row:
                m["_supersedes"] = {
                    "id": new_link,
                    "topic": row.get("topic"),
                    "ts": str(row.get("ts")),
                }
        dups = m.get("related_near_dups") or []
        if dups:
            m["_near_dups"] = sorted(dups)
    return memories


def conflict_report(conn, limit: int = 10) -> List[Dict[str, Any]]:
    """Known conflict/supersession pairs in the store (for auto-prefetch).

    - ``superseded``: new memory explicitly supersedes an old one
    - ``near_duplicate``: flagged at write time, not yet adjudicated
    Ordered newest first, capped at ``limit``.
    """
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, ts, topic, supersedes_id, superseded_by_id, related_near_dups
        FROM memories
        WHERE supersedes_id IS NOT NULL
           OR superseded_by_id IS NOT NULL
           OR related_near_dups != '{}'::integer[]
        ORDER BY ts DESC
        LIMIT %s;
        """,
        (limit,),
    )
    out: List[Dict[str, Any]] = []
    seen = set()
    for mid, ts, topic, sup_id, sup_by, dups in cur.fetchall():
        if sup_id and (sup_id, mid) not in seen:
            seen.add((sup_id, mid))
            out.append({"type": "superseded", "old_id": sup_id, "new_id": mid,
                        "new_topic": topic, "ts": str(ts)})
        if dups:
            for other in sorted(dups):
                if (min(mid, other), max(mid, other)) not in seen:
                    seen.add((min(mid, other), max(mid, other)))
                    out.append({"type": "near_duplicate", "old_id": min(mid, other),
                                "new_id": max(mid, other), "new_topic": topic,
                                "ts": str(ts)})
    return out[:limit]


def recall_chunks(conn, hermes_session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM sessions WHERE hermes_session_id = %s;",
        (hermes_session_id,),
    )
    row = cur.fetchone()
    if not row:
        return []
    sid = row[0]
    cur.execute(
        """
        SELECT seq, content, hash
        FROM chunks
        WHERE session_id = %s
        ORDER BY seq DESC
        LIMIT %s;
        """,
        (sid, limit),
    )
    return _rows_to_dicts(cur.fetchall(), ["seq", "content", "hash"])


def recall_affects(conn, kind: Optional[str] = None, label: Optional[str] = None) -> List[Dict[str, Any]]:
    cur = conn.cursor()
    where: List[str] = []
    params: List[Any] = []
    if kind:
        where.append("kind = %s")
        params.append(kind)
    if label:
        where.append("label ILIKE %s ESCAPE '\\'")
        params.append(_like_pattern(label))
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    cur.execute(
        f"""
        SELECT id, ts, kind, label, intensity
        FROM affects{clause}
        ORDER BY intensity DESC, ts DESC;
        """,
        tuple(params),
    )
    return _rows_to_dicts(cur.fetchall(), ["id", "ts", "kind", "label", "intensity"])


def state_summary(conn) -> Dict[str, Any]:
    """Counts + full hash-chain verification across all sessions."""
    from .integrity import verify_all

    cur = conn.cursor()
    counts = {}
    for table in ("memories", "sessions", "chunks", "affects"):
        cur.execute(f"SELECT COUNT(*) FROM {table};")
        counts[table] = int(cur.fetchone()[0])
    cur.execute("SELECT COUNT(*) FROM memories WHERE embedding_json IS NOT NULL;")
    counts["memories_embedded"] = int(cur.fetchone()[0])
    chain = verify_all(conn)
    return {
        "counts": counts,
        "hash_chain": {
            "sessions_ok": chain["sessions_ok"],
            "sessions_failed": chain["sessions_failed"],
            "failures": chain["failures"],
            "ok": chain["ok"],
        },
    }
