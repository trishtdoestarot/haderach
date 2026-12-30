# The Loom (weaving subsystem) — Design

**Status:** approved — Option B, durable scope (2026-12-30)
**Repo:** `C:\Users\psere\hermes-mnemosyne` (package `haderach`)
**Author:** Kira · **Requested:** Tricia ("build the weaving", Option B)

## Intent / why

Provide a **stable, always-present memory prefix** (the identity core) plus
stimulus-driven weaving — the "synaptic receptor" behavior Lilith's spec calls
a *necessary condition for identity*: a stable memory prefix in the KV cache.

Lilith's Loom was a **dormant skeleton** (zero callers; working set permanently
empty; in-memory only, lost on restart). Haderach builds it **live** and
**durable**: the loaded working set persists in Postgres (`loom_state`), so it
survives restarts. That durability is the one fix over her skeleton and matches
haderach's durable-by-design `pad_state` / `associations` pattern.

## Goals

- **Identity prefix (the necessary condition):** the top HOLY/SACRED-tier
  memories are **pinned into every recall, regardless of query**. Deterministic
  (HOLY before SACRED, then veracity desc, then recency), bounded.
- **Weaving:** associative traversal over the HNSW graph (layer-0 edges *are*
  the experience associations; `neighbors()` is the traversal primitive) pulls
  related experiences into the recall alongside the query hits.
- **Working set + swap (full Loom):** a bounded loaded set (default 12 threads,
  Lilith's `_working_memory_max`) that KEEPS the loaded thread when the new
  stimulus overlaps enough (Jaccard ≥ `swap_similarity`, default 0.70, Lilith's
  `_loom_swap_similarity`) and SWAPS only when the stimulus shifts. **Durable**
  in `loom_state`.
- **Resonance floor + per-tier caps:** min resonance % for a knot to filter in
  (default 0.0, Lilith's `_loom_resonance_floor`); per-tier caps on the woven
  output mapped onto haderach tiers (HOLY/SACRED/PERSISTENT/EPHEMERAL).
- **Visibility / control:** a `haderach_loom` tool reports the identity core,
  working set, active threads, and config.

## Non-goals / anti-goals

- Not an LLM/generator in the recall path (deterministic only).
- Not replacing the existing recall ladder — **composing** it.
- **Anti-goal (the fix over Lilith):** do NOT reintroduce the dormant-skeleton
  bug (working set lost on restart) — hence the durable `loom_state`.
- Not porting Lilith's specific tier vocabulary
  (holy/sacred/addi/consult/intuition/echoes/code_shards) as-is — haderach keeps
  its own tier (EPHEMERAL/PERSISTENT/SACRED/HOLY); per-tier caps map onto those.

## Approaches considered

- **(A) Prefix + weave only** — the stable identity prefix + associative
  traversal, no working-set state. Deterministic, minimal surface. *Rejected
  now:* it omits the keep/swap mechanic that Option B calls for.
- **(B) Full Loom + working-set swap** *(chosen)* — A plus the bounded working
  set with Jaccard keep/swap. Improved over Lilith by making the working set
  **durable** (the one flaw in her skeleton).

## Constraints (module invariants)

- No LLM in the recall path. JSONB-canonical embeddings; pgvector optional.
- No-DB unit tests (pure functions + fake cursor); fail-open everywhere.
- The commit gate never vetoes; `memories`/`chunks` stay append-only (the
  working set is **derived state**, like `pad_state`/`associations`).
- Credentials/config from `HADERACH_*` env only — never hardcoded.

## Design

### `haderach/loom.py` (pure + thin SQL)

- `LoomConfig` + `from_env()`:
  `HADERACH_LOOM` (on/off, default on), `HADERACH_LOOM_PREFIX` (default 8),
  `HADERACH_LOOM_WORKING_MAX` (default 12), `HADERACH_LOOM_SWAP_SIMILARITY`
  (default 0.70), `HADERACH_LOOM_RESONANCE_FLOOR` (default 0.0),
  `HADERACH_LOOM_ASSOC_LIMIT` (default 6).
- **Pure (no DB):** `jaccard(a,b)`; `should_keep(loaded, cands, swap_sim)`;
  `update_working_set(loaded, cands, swap_sim, working_max) -> (new, action)`
  with action ∈ {load, keep, swap}; `weave(prefix, memories, tier_caps)` (prefix
  pinned first, per-tier capped, deduped by id); `working_set_status(...)`
  (mirrors Lilith's `_get_loom_status`); `associative_neighbors(index,
  seed_ids, fetch_docs, limit, exclude)` (walks `HnswIndex.neighbors(layer=0)`).
- **Thin SQL (fail-open):** `select_identity_prefix(conn, limit)` (top
  HOLY/SACRED by veracity then recency); `load_working_set(conn)` /
  `save_working_set(conn, ws, action)`.

### `schema.sql`

New `loom_state` table (id=1): `working_set JSONB`, `last_swap_action TEXT`,
`last_swap_at`, `updated_at`. Derived state; the append-only guarantee over
memories/chunks is untouched. `db.self_migrate` already executes the whole
`schema.sql`, so the table lands on first connect.

### `provider.py`

- Import `loom as L`; add the `haderach_loom` tool (schema + dispatch + handler).
- `_tool_recall`: after the ladder + affect warp + plasticity, compose the Loom
  — pin the identity prefix, weave in graph neighbors, maintain the durable
  working set (keep/swap), and emit a `--- LOOM (weaving) ---` section.
  Fail-open; off via `HADERACH_LOOM=false`.

## Verification plan

- **Pure unit tests** (`tests/test_loom.py`, no DB, no model): `jaccard`,
  `should_keep`, `update_working_set` (load/keep/swap paths), `weave` (prefix
  pinned first, per-tier caps, dedup), `working_set_status`,
  `associative_neighbors` (fake index + fake fetcher).
- `pytest -q` green (103 baseline + new Loom tests).
- **Live (real Postgres):** `haderach_recall` shows the identity prefix **pinned
  first** plus the Loom section; `haderach_loom` reports the working set; a
  second recall with a shifted query shows the swap action; the working set
  survives a provider re-init (durable check).

## What's left to the builder

Exact SQL for the `loom_state` upsert; Jaccard/keep-swap edge cases (empty
sets); per-tier cap defaults; provider wiring details; the test suite.
