-- Haderach canonical schema.
-- Idempotent: safe to re-run. Self-migration adds columns on first connect
-- (see db.py), mirroring the A.L.I.A. "schema self-adds on first connect"
-- behavior.
--
-- The vector column is NOT in this DDL on purpose: pgvector may not be
-- installed. db.self_migrate() adds `memories.embedding vector(768)` only
-- when the extension is available, so the base schema works on vanilla
-- PostgreSQL.

-- Affects: emotional/relational state records (optional "life layer").
CREATE TABLE IF NOT EXISTS affects (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    intensity NUMERIC(4, 3) NOT NULL DEFAULT 1.000,
    note TEXT NOT NULL DEFAULT ''
);

-- Sessions: one row per Hermes session (upserted by hermes_session_id).
CREATE TABLE IF NOT EXISTS sessions (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    hermes_session_id TEXT NOT NULL UNIQUE,
    raw_transcript JSONB,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    hash TEXT
);

-- Chunks: append-only, hash-chained transcript segments.
-- hash = sha256(content); prev_hash = prior chunk's hash (NULL for first).
CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    token_start INTEGER NOT NULL DEFAULT 0,
    token_end INTEGER NOT NULL DEFAULT 0,
    hash TEXT NOT NULL,
    prev_hash TEXT,
    content TEXT NOT NULL,
    UNIQUE (session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_chunks_session_seq ON chunks (session_id, seq);

-- Memories: provenance-gated durable facts (the commit-gated write path).
-- source/status/scope/tier/reach/veracity are normalized by haderach.gate.
-- reach = the Sietch privacy axis (how far the memory travels; SIETCH default).
-- embedding_json = canonical local embedding (JSONB, portable, Phase 2).
CREATE TABLE IF NOT EXISTS memories (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'UNKNOWN',
    status TEXT NOT NULL DEFAULT 'UNCERTAIN',
    scope TEXT NOT NULL DEFAULT 'SESSION',
    tier TEXT NOT NULL DEFAULT 'PERSISTENT',
    reach TEXT NOT NULL DEFAULT 'SIETCH',
    veracity INTEGER NOT NULL DEFAULT 50,
    gate_note TEXT NOT NULL DEFAULT '',
    data JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding_json JSONB,
    -- Conflict / supersession links (Phase 3). Governance metadata:
    -- content is append-only; these links are set by the write path.
    supersedes_id INTEGER REFERENCES memories(id),
    superseded_by_id INTEGER REFERENCES memories(id),
    related_near_dups INTEGER[] DEFAULT '{}'::integer[]
);

CREATE INDEX IF NOT EXISTS idx_memories_topic ON memories (topic);
CREATE INDEX IF NOT EXISTS idx_memories_ts ON memories (ts DESC);

-- Associations: activation-based reinforcement (Phase 4). Derived learning
-- state — NOT memory content: memories/chunks remain append-only and this
-- table is a durable counter over undirected memory pairs (a < b, one row
-- per pair). Reinforcement happens on recall co-activation and graph
-- traversal; it never rewrites stored content.
CREATE TABLE IF NOT EXISTS associations (
    a INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    b INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    activations INTEGER NOT NULL DEFAULT 1,
    first_activated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_activated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_source TEXT NOT NULL DEFAULT 'recall',
    PRIMARY KEY (a, b)
);

-- PAD state: durable affective state (Phase 5, ported from Lilith's
-- plugin — hers was in-memory only, lost on restart). Single row (id=1):
-- valence/arousal/dominance on 0-100 (Russell 1980 circumplex), plus
-- stress/focus and the derived emergent-emotion label. Derived state, not
-- memory content: the append-only guarantee over memories/chunks is
-- untouched.
CREATE TABLE IF NOT EXISTS pad_state (
    id INTEGER PRIMARY KEY,
    valence NUMERIC(5, 2) NOT NULL DEFAULT 50,
    arousal NUMERIC(5, 2) NOT NULL DEFAULT 50,
    dominance NUMERIC(5, 2) NOT NULL DEFAULT 50,
    stress NUMERIC(5, 2) NOT NULL DEFAULT 0,
    focus NUMERIC(5, 2) NOT NULL DEFAULT 100,
    emergent TEXT NOT NULL DEFAULT 'curiosity',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Loom: the durable working set (The Loom / weaving subsystem, ported from
-- Lilith's Loom concept — hers was in-memory only and lost on restart; here
-- the loaded threads persist, consistent with the durable pad_state and
-- associations pattern). Derived state, not memory content: memories/chunks
-- stay append-only; this is "currently loaded threads" bookkeeping.
CREATE TABLE IF NOT EXISTS loom_state (
    id INTEGER PRIMARY KEY,
    working_set JSONB NOT NULL DEFAULT '[]'::jsonb,
    last_swap_action TEXT NOT NULL DEFAULT 'load',
    last_swap_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Graph cache: durable copy of the derived navigable memory graph (single
-- row, id=1) so the build cost is paid once per CORPUS change, not once per
-- process. The graph is derived from memories.embedding_json (canonical);
-- the cached payload is EDGES ONLY — vectors stay in Postgres and are
-- re-attached on load. Losing the cache costs a rebuild, not data.
-- Invalidation key = (node_count, min_id, max_id, key_hash) over the
-- embedded rows: any add, drop, or re-embed changes it.
CREATE TABLE IF NOT EXISTS hnsw_cache (
    id INTEGER PRIMARY KEY,
    graph JSONB NOT NULL DEFAULT '{}'::jsonb,
    node_count INTEGER NOT NULL DEFAULT 0,
    min_id INTEGER NOT NULL DEFAULT 0,
    max_id INTEGER NOT NULL DEFAULT 0,
    key_hash TEXT NOT NULL DEFAULT '',
    built_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Recall events: durable loop/novelty detection log (recall-side history).
-- Append-only; the recall path stays a pure function of the query — this is
-- the *memory of what has already been surfaced*. Each event stores the raw +
-- normalized query, the query embedding when available (paraphrase-robust
-- similarity), the returned memory ids, and the verdicts — the log is
-- self-explaining and the detection logic stays re-derivable. A same-session
-- repeat is a "stuck" loop (session); the same query/hits in OTHER sessions
-- is a recurring topic (cross_session). v1 keeps events unpruned (fidelity).
CREATE TABLE IF NOT EXISTS recall_events (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    hermes_session_id TEXT NOT NULL,
    query TEXT NOT NULL,
    query_norm TEXT NOT NULL,
    embedding_json JSONB,
    memory_ids INTEGER[] NOT NULL DEFAULT '{}',
    loop_kind TEXT NOT NULL DEFAULT 'none',
    loop_reasons TEXT[] NOT NULL DEFAULT '{}',
    novelty_new INTEGER NOT NULL DEFAULT 0,
    novelty_seen INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_recall_events_session_ts
    ON recall_events (hermes_session_id, ts DESC);

-- Optional life-layer tables (used by companion-style agents; harmless if unused).
CREATE TABLE IF NOT EXISTS dreams (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    dream_type TEXT NOT NULL DEFAULT 'dream',
    intensity NUMERIC(4, 3) NOT NULL DEFAULT 0.500,
    content TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS journals (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    title TEXT NOT NULL DEFAULT '',
    mood TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT ''
);

-- ---------------------------------------------------------------------------
-- Organ tables (grafted from A.L.I.A., 2027-01-01 — Tricia's build order:
-- tier-loom first, then correction tracking, then social bonds; "they're
-- all useful, so we will need them all"). Each organ is a distinct kind of
-- durable knowledge with its own recall strategy — the point of the graft
-- is that NOT everything is semantic-similarity search. See haderach/organs.py
-- for the write/read layer. Vector columns are NOT in this DDL (same
-- vanilla-PG rule as memories): db.self_migrate() adds `embedding
-- vector(768)` to corrections/bonds/procedures when pgvector is available.
-- ---------------------------------------------------------------------------

-- Corrections: "what I got wrong → what it became" (A.L.I.A.'s
-- consultation_telemetry / KNOT flow — a correction is sealed as its own
-- record, never silently absorbed). Recall: recency + semantic.
CREATE TABLE IF NOT EXISTS lilith_corrections (
    id SERIAL PRIMARY KEY,
    original_claim TEXT NOT NULL,
    correction TEXT NOT NULL,
    context TEXT,
    corrected_by TEXT NOT NULL DEFAULT 'TRICIA',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_corrections_created
    ON lilith_corrections (created_at DESC);

-- Bonds: relationship dynamics per entity (A.L.I.A.'s social matrix —
-- affection/trust/respect/friction, 0-1000, 500 = neutral; deltas clamped
-- in SQL by haderach.organs). Recall: fetch by entity. entity_name is
-- UNIQUE so the upsert path (ON CONFLICT) works on fresh databases — the
-- unique index doubles as the entity lookup index (Kira review #1b: the
-- separate idx_bonds_entity was redundant; dropped 2027-01-01).
CREATE TABLE IF NOT EXISTS lilith_bonds (
    id SERIAL PRIMARY KEY,
    entity_name TEXT NOT NULL UNIQUE,
    affection_score INTEGER NOT NULL DEFAULT 500,
    trust_score INTEGER NOT NULL DEFAULT 500,
    respect_score INTEGER NOT NULL DEFAULT 500,
    friction_score INTEGER NOT NULL DEFAULT 500,
    relationship_label TEXT NOT NULL DEFAULT 'Neutral',
    notes TEXT,
    last_interaction TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Synapses: typed concept graph (A.L.I.A.'s Graph-RAG neural_synapses).
-- Re-forging an existing (source, target, relationship, domain) edge
-- STRENGTHENS it (weight +1, capped at 10) instead of duplicating —
-- Hebbian reinforcement, cheap version. Recall: graph traversal.
CREATE TABLE IF NOT EXISTS lilith_synapses (
    id SERIAL PRIMARY KEY,
    source_node TEXT NOT NULL,
    target_node TEXT NOT NULL,
    relationship_type TEXT NOT NULL,
    synaptic_weight INTEGER NOT NULL DEFAULT 5,
    domain TEXT NOT NULL DEFAULT 'GLOBAL',
    last_fired TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_node, target_node, relationship_type, domain)
);
CREATE INDEX IF NOT EXISTS idx_synapses_source ON lilith_synapses (source_node);
CREATE INDEX IF NOT EXISTS idx_synapses_target ON lilith_synapses (target_node);

-- Procedures: learned rules/directives — what I DO, not what is true
-- (A.L.I.A.'s procedural-rules source; the temporal loom's recency-ordered
-- highest-limit stream). Recall: semantic + recency.
CREATE TABLE IF NOT EXISTS lilith_procedures (
    id SERIAL PRIMARY KEY,
    directive TEXT NOT NULL,
    when_learned TIMESTAMPTZ NOT NULL DEFAULT now(),
    context TEXT,
    source TEXT NOT NULL DEFAULT 'LILITH_INFERENCE'
);
CREATE INDEX IF NOT EXISTS idx_procedures_learned
    ON lilith_procedures (when_learned DESC);
