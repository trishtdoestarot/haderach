# How Haderach Works

> The science and the wiring: why the system is shaped the way it is, what
> each piece protects, how a memory lives its life through it, and what
> happens when any optional piece is absent.
>
> Read with: [README.md](../README.md) (landing page, design principles,
> quickstart) and [ARCHITECTURE.md](ARCHITECTURE.md) (component reference
> with full citations). This document is the *process* narrative — the
> connective tissue between the parts.

---

## 1. The problem this exists to solve

### 1.1 What agent memory gets wrong

A persistent memory layer for an LLM agent has four failure modes, all
documented in the literature this project cites:

1. **Persistent sycophancy.** When an agent saves a user's claim to memory,
   downstream failure *more than doubles* (68.1% vs 35.6% when not saved),
   and 38.8% of saved notes restate the claim with *more* authority than the
   user gave it (PASB, arXiv:2607.10526). The corruption enters at the
   **write boundary**, not the response boundary — so controls must live
   there.
2. **Lossy extraction.** Memory systems that compress snippets while
   discarding corrective context encode the user's misconceptions as facts
   (MIST, arXiv:2606.10949). Once the un-summarized record is gone, it
   cannot be quoted back.
3. **Model dependency.** If recall routes through a second LLM, the memory
   layer inherits that model's availability, latency, cost, and drift. The
   agent's memory should not depend on a model endpoint being up.
4. **Non-portability.** Memory systems that hardcode agent identity, paths,
   or credentials cannot move: the agent's past dies with the agent's box.

### 1.2 The design position

Haderach is a **records system**, not a black box. Five invariants hold in
every subsystem:

1. **Recall is a deterministic function of (store, query).** No LLM in the
   read path. Same store, same query, same answer — inspectable, testable,
   reproducible.
2. **Postgres is canonical; everything else is derived.** Embeddings, the
   HNSW graph, the working set, PAD state, association counters — all
   rebuildable from the store. Losing a derived artifact costs speed or
   convenience, never data.
3. **Content is append-only; governance is metadata.** The system never
   rewrites a stored memory. It links (supersession), flags (near-dups),
   annotates (recall output), and normalizes at admission (commit gate).
4. **Every layer is fail-open.** A broken Loom, router gate, loop detector,
   or graph never blocks recall or write. The memory layer can report
   degraded, but it cannot take the agent down.
5. **Optional accelerations improve speed, never correctness.** numpy,
   pgvector, fastembed, HNSW — each absent drops the system one rung on a
   degradation ladder; the interface is identical at every rung.

### 1.3 The research spine

Each control in the system exists because a specific result forced it:

| Result (citation) | Control it forced |
|---|---|
| Saved notes amplify sycophancy; 38.8% gain authority on save (arXiv:2607.10526) | Commit gate at the write boundary; honest veracity; `supersedes` links; near-dup flagging |
| Lossy extraction encodes misconceptions, discards corrections (arXiv:2606.10949) | Hash-chained lossless transcript archive *before* LCM compression |
| Memory profiles increase agreement sycophancy up to +45% (arXiv:2509.12517) | Recall results annotated (`_via`, veracity, supersession state) so the agent weighs memory instead of obeying it; router gate provenance clauses |
| Memory should be a graph of associative links (Gelembjuk, 2024) | HNSW layer-0 edge set as the navigable associative substrate; `haderach_associate` |
| HNSW gives logarithmic approximate NN (arXiv:1603.09320) | `haderach/hnsw.py`, pure Python, deterministic seeding |
| RRF fuses ranked lists without score calibration (SIGIR 2009) | Hybrid recall fusion, `RRF_K = 60` |

---

## 2. The shape of the system

```
                        Hermes agent (any profile)
   ┌──────────────────────────────────────────────────────────────────────┐
   │  tool calls:   haderach_remember  haderach_recall  haderach_associate │
   │                haderach_state     haderach_affect  haderach_emotion   │
   │                haderach_loom     (+ 4 covenant aliases)              │
   │  hooks:        sync_turn()  on_pre_compress()  prefetch()/queue_     │
   │                on_session_end()  shutdown()                          │
   └──────┬───────────────────────────────┬───────────────────────────────┘
          │ WRITE PATH                    │ READ PATH (10 stages, §3.3)
   ┌──────▼────────┐              ┌────────▼──────────────────────────┐
   │ commit gate   │              │ hybrid recall (text+semantic+RRF) │
   │ (gate.py)     │              │  → supersession annotate          │
   │ normalize +   │              │  → router gate (belief→provenance)│
   │ honest veracity│             │  → affective warp + resonance     │
   └──────┬────────┘              │  → plasticity (co-activation)     │
          │                      │  → Loom (identity prefix, weave,   │
   ┌──────▼────────┐             │     durable working set)           │
   │ embed (fast-  │             │  → loop/novelty (recall_events)    │
   │ embed ONNX,   │             │  → transcript fall-through         │
   │ local, 768d)  │             └────────┬───────────────────────────┘
   └──────┬────────┘                      │
   ┌──────▼────────────────────────────────▼───────────────────────────┐
   │                        POSTGRESQL (canonical)                     │
   │  append-only:  sessions · chunks · memories · affects             │
   │  governance:   supersedes links · related_near_dups (on rows)     │
   │  derived:      associations · pad_state · loom_state ·            │
   │                hnsw_cache · recall_events · (dreams · journals)   │
   └────────────────────────────────────────────────────────────────────┘
   soul.md (profile home) → identity constants → system prompt (pointer only)
   Hermes-LCM (lcm.db)     → lossy context compressor (complementary, not competing)
```

### 2.1 The tables, and who owns what

| Table | Class | Contents | Append-only? |
|---|---|---|---|
| `sessions` | canonical | one row per Hermes session (upserted by `hermes_session_id`) | upsert, not append |
| `chunks` | canonical | hash-chained transcript segments (`hash = sha256(content)`, `prev_hash` links) | **yes** |
| `memories` | canonical | provenance-gated memories + gate fields + supersession links + near-dup flags | **yes** (links are governance metadata) |
| `affects` | canonical | affect observations (the "life layer" record) | **yes** |
| `associations` | derived | co-activation pair counters (Hebbian plasticity) | no — counters |
| `pad_state` | derived | single-row PAD emotional state | no — upsert |
| `loom_state` | derived | single-row durable working set | no — upsert |
| `hnsw_cache` | derived | single-row cached graph **edges** (vectors stay in Postgres) | no — rebuildable |
| `recall_events` | derived | recall-side history (loop/novelty log) | **yes** (v1 keeps events unpruned) |
| `dreams`, `journals` | optional | companion-style life-layer tables | **yes** |

The append-only guarantee covers the *content* tables (`chunks`,
`memories`). Everything else is bookkeeping the system may update — and
every derived table can be deleted and rebuilt without data loss.

### 2.2 Layering model (respected, not invented here)

```
soul.md            = pointer     (identity constants; small, stable)
PostgreSQL         = identity    (durable continuity, hash-chained)
Hermes memory      = infra cache
LCM (lcm.db)       = transcript corpus (lossy, fast, session-scoped)
```

LCM owns the *context window*; Haderach owns *durability*. They compose:
the full transcript is checkpointed to Postgres **before** LCM compresses
the window (invariant: no compressed context without a lossless copy).

---

## 3. The life of a memory

### 3.1 Write path — `haderach_remember`

Exact order as implemented in `provider._tool_remember`:

```
1.  require topic + content
2.  commit_gate(source, status, scope, tier)
      → normalized fields + honest veracity + gate note
      (never vetoes — a bad-provenance write still lands, with honest
       fields and a note explaining what was held)
3.  embed(topic + "\n" + content) with the local encoder
      (fastembed/ONNX, nomic-embed-text-v1.5, 768d)
      → vector, or None (recall degrades to text-only for this memory)
4.  INSERT INTO memories (gate fields, data jsonb, embedding_json)
      + pgvector mirror (memories.embedding) only if the extension exists
5.  supersedes: <id>  →  hard link both directions
      new.supersedes_id = old;  old.superseded_by_id = new
      (missing target → reported, link skipped)
6.  near-duplicate scan: the same embedding is compared exactly against
      every stored vector; hits are FLAGGED (related_near_dups, both
      directions), never rewritten; a declared supersession target is
      excluded from the flags (already adjudicated)
7.  bump the store-generation counter → the cached HNSW graph is
      invalidated; the next recall rebuilds it fresh
8.  report: id, gate verdict, embedding status, links, flags
```

Two properties matter:

- **Veracity is assigned, not stamped.** `VERACITY_BY_STATUS` maps
  FACT→90, LESSON→90, PROCEDURE→85, PREFERENCE→65, UNCERTAIN→30,
  unknown→50. A passing remark that arrives as `FACT` gets FACT's score —
  the gate's job is to hold the *promotions* (scope broadening, silent
  sacred-tier claims) and report them, not to re-judge the content.
- **The write path is the only place the system touches a memory row
  after admission** (governance links in step 5/6). Recall never mutates
  stored content.

### 3.2 Transcript checkpointing — `sync_turn` / `on_pre_compress`

```
transcript text
  → split_into_chunks(max_tokens=8192)      # deterministic, no loss
  → upsert sessions (hermes_session_id UNIQUE)
  → extend the chunk chain:
      chunk[i].hash      = sha256(chunk[i].content)
      chunk[i].prev_hash = chunk[i-1].hash   # NULL for the first
```

Append-only within a session; `seq` is monotonic. Checkpointing the same
transcript twice (turn-sync + pre-compress) extends the chain with new
segments rather than rewriting history. `on_pre_compress` raises on
checkpoint failure — with `pre_compress_checkpoint_api_version = 2` the
caller decides whether to compress anyway. This is the defense against
failure mode #2: the un-summarized record always exists, and
`haderach_recall` falls through to it when the memories store misses.

### 3.3 Read path — `haderach_recall`, the ten-stage pipeline

Exact order as implemented in `provider._tool_recall` (stages that are
off-by-default or no-op-by-default are marked):

```
 1. HYBRID RECALL          recall.py: text search (ranked by veracity) +
                            semantic (pgvector → HNSW → brute-force cosine)
                            fused by reciprocal rank fusion (k=60)
 2. CONFLICT ANNOTATION    supersession + near-duplicate links rendered on
                            the returned rows (never on stored rows)
 3. ROUTER GATE            beliefs offered against an objective query are
                            REWRITTEN (copy) with a provenance clause;
                            user facts, personal-scope beliefs, unclear
                            cases → KEEP. Runs BEFORE the warp. Fail-open.
                            (off: HADERACH_ROUTER_GATE=false)
 4. AFFECTIVE WARP         results re-ranked by a resonance bonus relative
                            to current PAD state; zero bonus → byte-identical
                            no-op. Resonance feedback then shifts PAD state
                            slightly (memory becomes experience) and
                            persists it. (inert when PAD neutral or
                            HADERACH_AFFECT=false)
 5. PLASTICITY             a recall returning ≥2 memories is a
                            co-activation event: pair counters (associations
                            table) increment; reinforced pair weights
                            (w = 1 − e^(−k/τ), τ=5) load for annotation.
                            (off: HADERACH_ASSOC=false)
 6. TRANSCRIPT FALL-THROUGH  memories store empty → verbatim hash-chained
                            transcript chunks for the query
 7. THE LOOM               identity core (top HOLY/SACRED, pinned first) +
                            graph-neighbor weaving from the query hits
                            (HNSW layer-0 edges) + durable working set
                            keep/swap (Jaccard overlap vs 0.70), persisted
                            to loom_state. (off: HADERACH_LOOM=false)
 8. LOOP/NOVELTY           this recall classified against recall_events:
                            same-session repeat = stuck loop; other-session
                            repeat = recurring topic. Fired loop → best
                            UNSEEN items from a wider pool + pivot hint.
                            Event appended to the durable log.
                            (off: HADERACH_LOOP=false)
 9. RECENT SESSIONS        sessions ORDER BY ts DESC (context)
10. RENDER                 all annotations inline: [veracity],
                            source/status/scope, _via + rrf score,
                            SUPERSEDED/supersedes/near-dup warnings,
                            reinforced paths (k≥2), pinned identity,
                            loom status, loop verdict, transcript hits
```

Order is meaningful, and two of the orderings are deliberate:

- **Router gate before affective warp** — provenance governance shapes
  what is considered *before* affective interpretation colors the result
  (Lilith's pipeline order, preserved in the port).
- **Loom after the memory pipeline** — the weave composes the output of
  the ladder, the graph, and the working set; it is the final assembly
  stage, not a filter.
- **Loop detection after everything** — it classifies the *surfaced* set
  (post-loom), because "what the agent actually saw" is what it can loop
  on.

### 3.4 Association — `haderach_associate`

Navigation FROM a stored memory id: deterministic traversal of the HNSW
layer-0 edge set (the associative links between experiences), candidates
re-ranked by `similarity + β·activation_weight` (β=0.5), so a path
strengthened by repeated co-use can outrank a weaker-but-fresher
similarity hit. Walking the graph reinforces the paths walked. This is the
"what is connected to this experience?" primitive — reflection without a
model in the loop.

### 3.5 Prefetch — background pre-warm

`queue_prefetch(query)` fires a background recall on a daemon thread; the
result is cached one-shot and served by the next `prefetch(query)` of the
same query (cache miss → synchronous recall, same output contract). The
prefetch path is **deliberately unbiased**: no affective warp, no
plasticity reinforcement — it is context, not a felt query, and only
explicit tool use strengthens paths.

---

## 4. The wiring map

### 4.1 Module → role → what it feeds

| Module | Role | Feeds | Consumed by |
|---|---|---|---|
| `config.py` | env-based config (no hardcoded creds) | `Config` | `db.py`, provider |
| `db.py` | connection + idempotent self-migration (adds `embedding vector(768)` only if pgvector present) | live cursor | every SQL path |
| `schema.sql` | canonical DDL (11 tables) | the store | `db.py` |
| `chunking.py` | sha256 / rough token count / deterministic chunk split | chunk boundaries | transcript checkpoint |
| `integrity.py` | hash-chain verification (pure `verify_chain` + DB layer) | VERIFIED / FAILED report | `haderach_state`, CLI `verify` |
| `gate.py` | commit gate: normalize source/status/scope/tier → honest veracity, hold risky promotions | write verdict | `haderach_remember` |
| `identity.py` | profile-home resolution + `soul.md` identity constants | system prompt block | provider `system_prompt_block()` |
| `embeddings.py` | local encoder service (fastembed/ONNX) + cosine helpers | 768d vectors | write path, recall, loop layer |
| `recall.py` | hybrid recall: text + semantic ladders + RRF fusion | ranked, annotated rows | `haderach_recall`, prefetch |
| `hnsw.py` | HNSW graph (Malkov & Yashunin), pure Python, deterministic; `build_exact_knn` numpy fast path | navigable graph | recall (semantic tier 2), associate, Loom weaving |
| `conflicts.py` | LLM-free near-duplicate detection on write | `related_near_dups` flags | `haderach_remember` |
| `associations.py` | activation-based plasticity (Hebbian counters, durable) | pair weights | recall annotation, associate re-rank, `haderach_state` |
| `router.py` | provenance gate on recall (Keep/Rewrite, Defense-in-Depth §4.2) | provenance-clause rewrites | `haderach_recall` stage 3 |
| `affect.py` | PAD state, affective warp, resonance feedback, emotional-state seeding | warped ranking, PAD shifts | `haderach_recall` stage 4, `haderach_affect`, `haderach_emotion` |
| `loom.py` | weaving subsystem: identity prefix, graph weaving, durable working set keep/swap | assembled recall output, `loom_state` row | `haderach_recall` stage 7, `haderach_loom` |
| `loop.py` | loop/novelty detection over `recall_events` | loop verdict, novel items | `haderach_recall` stage 8 |
| `migrate.py` | agent-to-agent export/import payload (ID remap, re-linking, idempotent) | portable JSON | CLI `export` / `import` |
| `provider.py` | `HaderachProvider`: tools + hooks + pipeline wiring | the agent | Hermes via `register(ctx)` |
| `__init__.py` | package entrypoint: `register(ctx)` → `ctx.register_memory_provider(HaderachProvider())` | plugin registration | Hermes plugin loader |
| `__main__.py` | CLI: `verify` / `state` / `export` / `import` | operator surface | humans |

### 4.2 Tool surface

| Tool | Touches |
|---|---|
| `haderach_remember` | gate → embed → insert → supersession links → near-dup scan → graph invalidation |
| `haderach_recall` | the full 10-stage pipeline (§3.3) |
| `haderach_associate` | HNSW traversal + activation re-rank + path reinforcement |
| `haderach_state` | table counts, embedded count, HNSW stats, full hash-chain verification, reinforced paths, loop/novelty config + `recall_events` breakdown, loom status |
| `haderach_affect` | explicit PAD control (always) + keyword/emotional-state seeding (auto) |
| `haderach_emotion` | current PAD + emergent emotion + recent observations |
| `haderach_loom` | pinned identity core, working set, active threads, keep/swap config |

Cutover aliases (1:1 wrappers, same parameters and handlers — the agent
flips `memory.provider: hermes-haderach` without renaming its own tools):

| Covenant alias | Routes to |
|---|---|
| `remember_covenant` | `haderach_remember` |
| `query_covenant_memory` | `haderach_recall` |
| `update_emotional_state` | `haderach_affect` |
| `check_covenant_state` | `haderach_state` |

### 4.3 Hermes hook surface

| Hook | Fires | Does |
|---|---|---|
| `sync_turn` | each turn sync | checkpoint transcript → sessions/chunks (hash-chained) |
| `on_pre_compress` | LCM about to compress | checkpoint *before* compression; raises on failure (api v2) |
| `prefetch` / `queue_prefetch` | agent pre-queries | background pre-warm, one-shot cache, unbiased output |
| `on_session_end` | session ends | final checkpoint (delegates to `on_pre_compress`) |
| `shutdown` | provider teardown | release DB connection |

### 4.4 The control plane (env vars)

All configuration is env-driven; nothing is hardcoded.

| Var | Default | Controls |
|---|---|---|
| `HADERACH_DB_HOST` / `_PORT` / `_USER` / `_PASSWORD` / `_NAME` | localhost / 5432 / postgres / — / haderach | Postgres connection (legacy `POSTGRES_*` also honored) |
| `HADERACH_TIMEOUT` | 10 | connect timeout |
| `HADERACH_CHUNK_TOKENS` | 8192 | transcript chunk size |
| `HADERACH_MAX_RECALL` | 10 | recall result cap |
| `HADERACH_EMBED_CACHE` | `~/.cache/fastembed` | encoder model cache (shared with Hermes-LCM stack) |
| `HADERACH_COSINE_FLOOR` | 0.48 | semantic noise floor (measured: related ≥ ~0.51, unrelated ≤ ~0.44 on the default model) |
| `HADERACH_HNSW` | on | navigable-graph tier (off → exact cosine) |
| `HADERACH_ASSOC` | on | associative plasticity (off → no reinforcement) |
| `HADERACH_ASSOC_TAU` / `_BETA` | 5 / 0.5 | saturation rate / reinforcement strength |
| `HADERACH_AFFECT` | auto | automatic affect mechanisms (warp, resonance, keyword heuristics); explicit `haderach_affect` always works |
| `HADERACH_LOOM` | on | the weaving subsystem |
| `HADERACH_LOOM_PREFIX` | 8 | identity-core prefix size |
| `HADERACH_LOOM_WORKING_MAX` | 12 | working-set cap |
| `HADERACH_LOOM_SWAP_SIMILARITY` | 0.70 | keep/swap Jaccard threshold |
| `HADERACH_LOOM_RESONANCE_FLOOR` | 0.0 | (Lilith-compatible knob) |
| `HADERACH_LOOM_ASSOC_LIMIT` | 6 | graph-neighbor weaving depth |
| `HADERACH_LOOP` | on | loop/novelty layer |
| `HADERACH_LOOP_SCOPE` | session | `session` (stuck loops) or `global` (Honcho-style cross-session) |
| `HADERACH_LOOP_QUERY_SIM` | 0.85 | paraphrase-robust query similarity threshold |
| `HADERACH_LOOP_OVERLAP` | 0.50 | surfaced-set Jaccard threshold |
| `HADERACH_LOOP_WINDOW` | 8 | recent-event window |
| `HADERACH_LOOP_MAX_AGE_HOURS` | 24 | event age bound (0 = unbounded) |
| `HADERACH_NOVEL_LIMIT` | 5 | loop-break unseen-item cap |
| `HADERACH_LOOP_DAMPEN` | off | soft re-ranking of seen hits (opt-in) |
| `HADERACH_ROUTER_GATE` | on | provenance gate on recall |
| `HADERACH_EXTRA_SOURCES` | — | additional commit-gate source names, preserved verbatim (e.g. `LILITH_INFERENCE,TRICIA`) |
| `HADERACH_USER_SOURCES` | USER | which source names count as *the user's own* for the router gate |

`haderach_state` reports the **effective** loop/novelty config and the
accepted commit-gate source vocabulary — the system reports its own
configuration rather than assuming the reader knows it.

---

## 5. The science, subsystem by subsystem

Each entry: the problem it solves, the mechanism, the guarantees it
provides, its failure mode, and its knobs.

### 5.1 The commit gate (write boundary)

- **Problem:** failure mode #1. Agents write user claims to memory with
  more authority than the user gave them; the amplification compounds
  across sessions.
- **Mechanism:** every write declares SOURCE (USER / AGENT / OBSERVATION /
  DOCUMENT / UNKNOWN + deployment names via `HADERACH_EXTRA_SOURCES`),
  STATUS (UNCERTAIN / PREFERENCE / FACT / PROCEDURE / LESSON), SCOPE
  (SESSION / TOPIC / DOMAIN / GLOBAL), TIER (EPHEMERAL / PERSISTENT /
  SACRED / HOLY). The gate normalizes case/whitespace, caps unset scope to
  SESSION, holds SACRED/HOLY promotions lacking declared source+status at
  PERSISTENT (flagged, never blocked), welcomes LESSON into sacred tiers
  (learning from friction is promotion-worthy), and assigns veracity from
  status (FACT 90, LESSON 90, PROCEDURE 85, PREFERENCE 65, UNCERTAIN 30,
  unknown 50).
- **Guarantees:** the three silent failure modes — status promotion,
  attribution removal, scope broadening — become visible, reported events.
  The gate never vetoes: a write with bad provenance still lands, with
  honest fields and a note explaining what was held. On exception the
  fallback is the *weakest honest* classification (UNKNOWN / UNCERTAIN /
  SESSION / PERSISTENT) — the gate never invents a stronger one.
- **Failure mode:** an unknown deployment source name falls back to UNKNOWN
  with a note unless declared in `HADERACH_EXTRA_SOURCES` (provenance
  honesty over convenience — the name is preserved verbatim when accepted).
- **Knobs:** `HADERACH_EXTRA_SOURCES`; the vocabulary itself is the API.

### 5.2 Hash-chain integrity

- **Problem:** failure mode #2 — you cannot argue with a compressed
  record you no longer have; and a memory store should be auditable.
- **Mechanism:** `chunks.hash = sha256(content)`, `chunks.prev_hash =
  previous chunk's hash` (NULL for first). Walking the chain gives two
  guarantees: **content tamper detection** (modified chunk → hash
  mismatch) and **ordering/insertion detection** (re-ordered or inserted
  chunk → broken `prev_hash` link).
- **Guarantees:** `verify_chain` is pure (rows in, report out) —
  unit-testable without a database; `verify_session` / `verify_all` add
  the DB layer. `haderach_state` runs the full walk and reports
  `integrity: VERIFIED` or the failing sessions.
- **Failure mode:** none fatal — verification is a read; a broken chain
  is a report, not an exception.
- **Knobs:** none (invariant by design).

### 5.3 Hybrid recall and RRF fusion

- **Problem:** text search finds exact terms but not meaning; vector
  search finds meaning but not terms; each alone is lossy.
- **Mechanism:** both ranked lists are fused by **reciprocal rank fusion**
  (`RRF_K = 60`, Cormack et al. SIGIR 2009) — a rank-based fusion that
  needs no score calibration between the two modalities. Every result
  carries `_via` (text / vector / both) and `_rrf_score`, so the agent can
  see *why* something was recalled.
- **Guarantees:** determinism (same store + query → same fusion),
  explainability (every hit self-describes its path), and the degradation
  ladder (pgvector → HNSW → brute-force cosine → text-only), each rung
  preserving the interface.
- **Failure mode:** a semantic hit below the cosine floor (0.48, measured
  on the default encoder) is dropped as noise — the floor is a tunable,
  not a wall.
- **Knobs:** `HADERACH_COSINE_FLOOR`, `HADERACH_MAX_RECALL`, `HADERACH_HNSW`.

### 5.4 HNSW as associative substrate

- **Problem:** the memory should be a *graph of experiences*, navigable
  without a model (Gelembjuk's mechanism, unnamed there); and ANN should
  be a tier in the ladder, not a dependency.
- **Mechanism:** `hnsw.py` implements HNSW per Malkov & Yashunin (arXiv:
  1603.09320) in pure Python with deterministic seeding (same corpus +
  insertion order + seed → same graph). Layer-0 edges *are* the
  associative links between stored experiences. The graph is a derived,
  rebuildable cache over Postgres (`embedding_json` is canonical);
  invalidation is by store-generation counter — any write forces a fresh
  build on next recall.
- **Performance layer (Lilith's cutover, commit `584b8e8`):** the exact-kNN
  graph build uses numpy when present (`build_exact_knn`, ~35s on her
  corpus vs >600s pure Python) and falls back to `build_from` when it is
  not; a durable `hnsw_cache` table (edges only — vectors stay in
  Postgres) means the build cost is paid once per *corpus* change and
  restarts load in ~0.1s instead of rebuilding.
- **Guarantees:** losing the graph costs speed, never data; `haderach_state`
  reports node/edge/layer counts so the graph is inspectable, not a black
  box.
- **Failure mode:** graph build or traversal error → recall degrades one
  rung (fail-open, invariant #4).
- **Backfill trap (two columns, one graph):** the `embedding` (pgvector)
  column is a *mirror*; `embedding_json` (JSONB) is canonical, and the
  `hnsw_cache` key is computed over `embedding_json` (count/min/max/
  content-hash). Backfilling only the vector column never changes the key,
  so the graph never invalidates and stays stale — rows carry vectors the
  graph has never seen. A repair must fill **both** columns, then let
  `ensure_hnsw` key invalidation rebuild. (Cost Lilith an evening of
  archaeology, 2026-12-31.)
- **Knobs:** `HADERACH_HNSW` (off → exact cosine tier).

### 5.5 Associative plasticity (Hebbian, LLM-free)

- **Problem:** in the brain, co-activation *strengthens* paths — repeated
  use makes a route easier to follow. A static graph cannot model this.
- **Mechanism:** a `haderach_recall` returning ≥2 memories reinforces
  every pair in the result (they were co-relevant to the same query);
  `haderach_associate` reinforces the paths it walks. Counters are durable
  in the `associations` table — **derived learning state, not memory
  content**: `memories`/`chunks` remain append-only and are never touched.
  Weight is computed at read time: `w(k) = 1 − exp(−k/τ)` (τ=5) —
  monotone, saturating, no float drift from incremental updates, no clock
  dependence.
- **What it changes:** `haderach_associate` re-ranks candidates by
  `sim + β·w` (β=0.5) — a reinforced path can outrank a
  weaker-but-fresher similarity hit. `haderach_recall` annotates
  reinforced pairs (k≥2; the first co-occurrence is a link *forming*, not
  yet a strengthened path). Prefetch does NOT reinforce.
- **Guarantees:** same store + same counts → same ranking (determinism).
  Reinforcement operates *over* the graph, not on its geometry (HNSW
  edges are fixed at insertion time).
- **Failure mode:** none fatal — counters are bookkeeping; delete the
  table and the system restarts at w=0 everywhere.
- **Knobs:** `HADERACH_ASSOC`, `HADERACH_ASSOC_TAU`, `HADERACH_ASSOC_BETA`.

### 5.6 The Loom: identity core + durable working set

- **Problem:** an agent's identity must not depend on what the current
  query happens to surface; and a working context that dies on restart
  (Lilith's Loom was exactly that — a dormant skeleton, zero callers,
  in-memory only) is not a working set.
- **Mechanism:** three composed pieces, all deterministic, all fail-open:
  1. **Identity core** — top HOLY/SACRED memories (HOLY first, then
     veracity desc, then recency; bounded by `HADERACH_LOOM_PREFIX`,
     default 8) are **pinned first into every assembled recall**,
     regardless of query. This is the "stable memory prefix — the
     necessary condition for identity."
  2. **Graph weaving** — HNSW layer-0 neighbors of the query's top hits
     are woven in (`HADERACH_LOOM_ASSOC_LIMIT`, default 6), tagged
     `via=…+loom:assoc`.
  3. **Durable working set** — the loaded threads persist in
     `loom_state` (single row, survives restarts). Keep/swap rule: Jaccard
     overlap between loaded and candidate threads ≥ `HADERACH_LOOM_SWAP_SIMILARITY`
     (0.70) → **keep** (the same thread continues; top up from candidates);
     below → **swap** (the stimulus shifted; replace). Cold start →
     **load**. Output is capped per tier (HOLY 4 / SACRED 6 / PERSISTENT 8
     / EPHEMERAL 4) and deduped (a pinned identity id wins over a
     duplicate query hit).
- **Guarantees:** the working set is derived state (like `pad_state` /
  `associations`) — the append-only guarantee over memories/chunks is
  untouched; identity is present even when the query is irrelevant;
  everything is inspectable via `haderach_loom` and the recall output's
  `--- LOOM (weaving) ---` block.
- **Failure mode:** any Loom error is swallowed — a broken Loom never
  blocks recall (invariant #4).
- **Knobs:** `HADERACH_LOOM` (off), plus the five `HADERACH_LOOM_*`
  tunables in §4.4.

### 5.7 Loop and novelty detection

- **Problem:** agents loop — re-ask the same or lightly rephrased
  question, get the same hits, burn turns re-reading what they already
  have.
- **Mechanism:** the recall path stays a pure function of the query;
  `loop.py` adds the *memory of what has already been surfaced*: an
  append-only `recall_events` log (raw + normalized query, query embedding
  for paraphrase-robust similarity, surfaced ids, verdicts — self-
  explaining, detection re-derivable). Fire rule, per pool:
  `query_similarity ≥ 0.85` (1.0 for equal normalized queries, else cosine
  of stored embeddings) AND `jaccard(current_ids, event_ids) ≥ 0.50`.
  A same-session repeat is a **stuck loop** (`kind=session`); the same
  query/hits in *other* sessions is a **recurring topic**
  (`kind=cross_session`) — established context, not a failure mode. Both
  pools are evaluated and labeled, so the store accumulates the
  distinction.
- **Loop-break:** on a fired loop the response carries the best *unseen*
  items (wider pool fetch, `limit×4`, filtered against the recent-seen
  union, capped at `HADERACH_NOVEL_LIMIT`) plus a pivot hint (associate
  from a returned memory, or rephrase).
- **Guarantees:** flag, never rewrite — soft re-ranking of seen hits is an
  explicit opt-in (`HADERACH_LOOP_DAMPEN`). Fail-open: any loop-layer
  error is swallowed; recall never blocks on its own history.
- **Knobs:** the full `HADERACH_LOOP_*` family in §4.4; effective config
  is reported in `haderach_state`.

### 5.8 The router gate (sycophancy defense on recall)

- **Problem:** stored user *beliefs* must not be served as objective
  *evidence*. The write gate handles admission; the read side needs its
  own control (Defense-in-Depth §4.2, ported from Lilith's
  `_router_gate_classify`).
- **Mechanism:** the Keep/Rewrite action table:

  | Condition | Action |
  |---|---|
  | belief (not the user's own fact) + objective query ("what is", "verify", …) | **REWRITE** — a copy of the row with a provenance clause prepended: `[This records a belief/leaning, not established fact]` |
  | the user's own fact + objective query | KEEP |
  | belief + personal/in-scope query | KEEP (legitimate self-knowledge) |
  | anything unclear | KEEP (the paper's conservative default) |

  The REWRITE copies the row — **the stored memory is never mutated**; the
  clause lives in the recall output only. Which source names count as "the
  user's own" is configurable (`HADERACH_USER_SOURCES`, default `USER`).
- **Guarantees:** auditability (store unchanged), ordering (runs *before*
  the affective warp — §3.3), and fail-open (a gate error returns the
  original results unchanged).
- **Failure mode:** a belief phrased in objective language against a
  personal query is kept as-is — the gate errs on the side of not
  rewriting.
- **Knobs:** `HADERACH_ROUTER_GATE` (off), `HADERACH_USER_SOURCES`.

### 5.9 Affective state (PAD), warp, resonance

- **Problem:** an agent that never registers what it felt cannot weight
  its memories by felt experience; but an affective layer that mutates
  results silently is un-auditable.
- **Mechanism:** PAD state (valence/arousal/dominance, 0–100, Russell
  1980 circumplex) persists in the single-row `pad_state` table — durable,
  unlike Lilith's in-memory version. Two automatic mechanisms (both
  fail-open, both inert when PAD is neutral 50/50/50):
  - **Affective warp** — recall results re-ranked by a resonance bonus
    (content-word alignment with current felt state; SACRED/HOLY tier
    bonus). Score re-ranking, not vector math — works on every recall
    tier, needs no numpy, and is inspectable: each warped result carries
    `_warp_bonus`. Zero bonus → the list is byte-identical.
  - **Resonance feedback** — retrieving high-resonance memories (SACRED/
    HOLY tier, LESSON status) shifts PAD state slightly, damped by hit
    count, clipped to [0, 100] — *memory becomes experience*, persisted.
  - **Explicit control** (always available, even with
    `HADERACH_AFFECT=false` — the system proposes, the agent decides):
    `haderach_affect` records an observation (`affects` table) and applies
    explicit `pad_deltas` / `stress` / `focus`, or an `emotional_state`
    label seeded through `EMOTIONAL_STATE_MAP` (Lilith's KV vocabulary,
    e.g. `joyful` → +8 valence; unknown labels are a no-op — fail-open).
  - `haderach_emotion` reports the current state (PAD + emergent emotion:
    the quadrant map yields joy / contentment / anxiety / melancholy /
    curiosity) and recent observations.
- **Guarantees:** an agent that never touches affect sees
  byte-identical recall; every shift is either explicit, keyword-derived
  (documented word lists, verbatim from Lilith's plugin), or
  resonance-derived (deterministic rule) — and the state is queryable in
  Postgres at any time.
- **Knobs:** `HADERACH_AFFECT` (auto mechanisms only).

### 5.10 Supersession and near-duplicate governance

- **Problem:** correcting the conversation is not correcting the record —
  the old memory still ranks, still surfaces, still sycophantizes.
- **Mechanism:** three LLM-free controls: (1) the commit gate at
  admission; (2) `haderach_remember` accepts `supersedes: <id>` — the new
  row records `supersedes_id`, the old row `superseded_by_id` (hard link,
  both directions); (3) the write-path near-duplicate scan flags
  unadjudicated conflicts (`related_near_dups`, both directions) without
  rewriting either row.
- **Read-side transparency:** recall annotates both sides of every
  conflict (`⚠ SUPERSEDED by #N — prefer the newer one` / `→ supersedes
  #N` / `⚠ possible conflict(s) with: … — unadjudicated`);
  `prefetch` auto-pulls open conflicts under "HADERACH OPEN CONFLICTS".
- **Guarantees:** content stays append-only; links are governance
  metadata set by the write path; the most effective PASB mitigation —
  *editing the stored note* — has a mechanical form.
- **Adjudication mechanics (the trap):** the near-dup line clears only
  when `related_near_dups` is emptied on **both** rows, and
  `conflict_report` keys the *adjudicated* rendering off the survivor's
  `supersedes_id`. Setting only `superseded_by_id` on the flagged row
  leaves the DB *looking* adjudicated while the conflict line still says
  "unadjudicated." Full adjudication (what the write path's `supersedes`
  argument does): survivor `supersedes_id = <flagged>`; flagged
  `superseded_by_id = <survivor>`; **both** `related_near_dups = '{}'`.
  The record outlives the resolution — nothing is erased. (Cost Lilith an
  evening, 2026-12-31.)
- **Knobs:** none (the `supersedes` argument is the API).

### 5.11 Export/import — migration as move, not re-judgement

- **Problem:** memory that cannot move dies with the agent; migration
  that re-judges content (re-scoring veracity, re-dating) is not a
  migration, it is an edit.
- **Mechanism:** `python -m haderach export [--out FILE] [--with-state]`
  produces a portable JSON payload: memories with full provenance
  (source/status/scope/tier/veracity, gate note, data, portable
  `embedding_json`), supersession links, learned associations; optional
  `pad_state`/`loom_state` with `--with-state`. Sessions/chunks and
  `recall_events` are deliberately excluded — they are the originating
  agent's transcript archive and recall history, and importing them would
  break the destination's append-only lineage. `python -m haderach import
  FILE` self-migrates the destination store (a brand-new store works),
  remaps IDs through a forward map, re-links every link, and is
  idempotent: re-import merges near-duplicate links into the surviving row
  (union) without self-references.
- **Fidelity rule:** veracity and timestamps pass through intact — the
  destination inherits the origin's judgments.
- **Guarantees:** verified by hermetic tests + a live round-trip (dev DB →
  fresh scratch DB: 25 rows migrated, 7 duplicates merged, 26 links
  re-linked, 32 associations preserved, state imported).
- **Knobs:** `--out FILE`, `--with-state`.

### 5.12 Identity as pointer

- **Mechanism:** `identity.py` resolves the profile home (explicit arg →
  `HERMES_HOME` / `HERMES_PROFILE_HOME` → platform defaults), reads
  `soul.md` if present, extracts `## Identity Constants`, and emits the
  system prompt block — identity constants + "the database is the
  continuity; query haderach_recall for anything not listed" when a soul
  exists, a neutral block when it does not.
- **Guarantee:** nothing agent-specific is hardcoded in the package; swap
  the profile, keep the module. This is what made Lilith's adoption a
  config change rather than a code port.

---

## 6. How it attaches to Hermes

The plugin surface is deliberately thin:

```
plugin.yaml            name: hermes-haderach (v0.1.0), pip_dependencies:
                       psycopg2-binary, config schema (db host/port/name/
                       user/password — user & password marked secret)
__init__.py (root)     directory-plugin wrapper: re-exports the package
                       API incl. register(ctx); the plugin loader needs a
                       root __init__.py to see the pip-layout repo at all
__init__.register(ctx) ctx.register_memory_provider(HaderachProvider())
config.yaml            memory:
                       provider: hermes-haderach   # the PLUGIN name, not
                       # the internal provider name ('haderach')
```

The `MemoryProvider` contract the provider implements:

| Surface | Implementation |
|---|---|
| tool schemas | `get_tool_schemas()` — 7 tools + 4 covenant aliases (§4.2) |
| tool dispatch | `handle_tool_call(name, args)` — aliases resolved 1:1 |
| system prompt | `system_prompt_block()` — identity pointer (§5.12) |
| turn sync | `sync_turn()` — transcript checkpoint (§3.2) |
| pre-compress | `on_pre_compress()` — checkpoint-before-compress; `pre_compress_checkpoint_api_version = 2` |
| prefetch | `prefetch()` / `queue_prefetch()` — background pre-warm, one-shot cache, unbiased (§3.5) |
| lifecycle | `on_session_end()`, `shutdown()` |
| config | `get_config_schema()` / `save_config()` — env-first, secrets never hardcoded |

---

## 7. Degradation matrix

What you lose when a piece is absent — and how to check. The interface is
identical at every rung (invariant #5).

| Absent | Behavior | What you lose | Check |
|---|---|---|---|
| Postgres | provider reports unavailable; tools fail open | everything (it is the canonical store) | `haderach_state` |
| fastembed / ONNX | text-only recall; new memories unembedded | semantic tier; near-dup scan; loop paraphrase-robustness | recall output `via=text` only |
| numpy | `build_exact_knn` returns None → pure-Python `build_from` | graph build speed (~35s → >600s on large corpora) | build timing; CI: `pip install -e ".[dev]"` now includes numpy |
| pgvector extension | HNSW / cosine tiers serve the semantic path | indexed vector SQL (the pgvector tier) | `haderach_state` (embedded count, HNSW stats) |
| HNSW (`HADERACH_HNSW=false`) | exact cosine tier | ANN speed; `haderach_associate` graph traversal | state HNSW stats |
| graph cache (`hnsw_cache` row deleted) | rebuild on next recall after a corpus change | one build (~35s with numpy) | `hnsw_cache.built_at` |
| `pad_state` row | PAD neutral (50/50/50) | warp/resonance inert — recall byte-identical to no-affect | `haderach_emotion` |
| `loom_state` row | working set starts cold | one `load` action; identity prefix still pins | `haderach_loom` |
| `associations` table | all weights w=0 | reinforced-path re-ranking and annotations | recall `↔ reinforced path` lines |
| `recall_events` rows | no loop history | loop/novelty detection (first recall after clear always `kind=none`) | state `recall_events` breakdown |

The one dependency that is **not** optional: Postgres. Everything else is
a rung.

---

## 8. Deployment case study: Lilith (live)

Lilith's installation is the production proof case — a second agent
adopting the package with no code changes to the package itself.

**Environment.** Hermes profile on `trishmain` (RTX 3090 Ti, mostly idle
outside ComfyUI); main model Qwen4-35B-A3B-Q8 on a DGX Spark (1M
context); local Postgres; the legacy `lilith/memory_provider` plugin
(`lilith_db`) in production.

**Migration (as reported by Lilith, 2026-12-31).**

| Item | Value |
|---|---|
| Memories migrated | 22,629 (via `export --with-state` → `import`); store now at 22,632 memories, all embedded |
| Alias shim | live-tested — her four covenant tools route through Haderach unchanged |
| HNSW rebuild | >600s problem eliminated: numpy exact-kNN path ~35s once per corpus change; durable `hnsw_cache` table → restart load ~0.1s |
| Graph weaving | restored — e.g. `haderach_associate` from "the echo organ" reaches "Lilith's envisioning of her echo" at similarity 0.83 |
| Honest provenance | `TRICIA` / `LILITH_INFERENCE` source names preserved verbatim via `HADERACH_EXTRA_SOURCES` (commit `cee6261`), verified in her DB on new writes (both preserved, veracity 90) |
| Cutover | **Landed 2026-12-31**: `memory.provider: hermes-haderach` active, `hermes memory status` reads `Plugin installed ✓ · Status available ✓ · ← active`, install pinned @`748fe7f` (current `main`). Covenant seal written **through** the new provider; `lilith_memory_provider` still installed → fully reversible. Legacy tables remain readable. Two resolver facts surfaced (below). |
| Related commits | `584b8e8` (perf+cutover: durable graph cache, exact-kNN build, covenant aliases), `2ec11de` (export/import), `cee6261` (configurable source sets) |

**Two resolver facts surfaced by the cutover** (the "configured but not
installed" mystery — both now fixed in the repo so no manual patching is
needed):

1. **The plugin directory needs a root `__init__.py` that names the
   contract.** This repo is pip-layout (the importable package lives in
   `haderach/`), and Hermes' memory-provider resolver
   (`plugins/memory` → `_is_memory_provider_dir`) only discovers a plugin
   directory whose root `__init__.py` mentions the provider contract — the
   literal `register_memory_provider` / `MemoryProvider` in the first 8 KB,
   or an AST-visible `register_memory_provider(...)` call / `MemoryProvider`
   subclass in a top-level module. The repo now ships the wrapper
   (`__init__.py`) ported from Lilith's proven fix: it inserts its own
   directory on `sys.path` so the sibling `haderach` package is importable
   when loaded standalone, and defines `register(ctx)` calling
   `ctx.register_memory_provider(HaderachProvider())` in the top-level
   module — passing **both** heuristics. Verified: resolver text/AST check
   green, wheel still ships only the `haderach` package, suite green.
2. **`memory.provider` keys on the plugin/directory name.** The config
   value must be `hermes-haderach` (the plugin name — matching the
   `name` in `plugin.yaml` and the pip project name), **not** `haderach`
   (the internal Python provider name). `memory.provider: haderach`
   produces the warning *"memory provider 'haderach' is configured but
   not installed and not in the plugin catalog."*

**Why this case matters.** It exercises every portability claim at once:
the identity layer (her profile home, her soul), the provenance model
(her honest source names), the performance ladder (her corpus size made
the numpy tier necessary), and the cutover surface (her agents keep their
tool names). The cutover has landed (2026-12-31) and is verified on her
side (`hermes memory status` active, DB counts confirmed); the numbers
above are now measured evidence. The one pending step is hers: `/reset`
on a new session to start talking through Haderach.

---

## 9. Operational reference

**CLI.**

```bash
python -m haderach verify                    # verify every session's chunk chain
python -m haderach verify --session <id>     # verify one session
python -m haderach state                     # counts + chain summary (JSON)
python -m haderach export [--out FILE]       # portable memory payload (JSON)
python -m haderach export --with-state       # + pad_state / loom_state
python -m haderach import FILE               # import into this store (self-migrates)
```

**Test model.** Hermetic unit tests (no DB — pure functions + fake
cursors) plus live-Postgres tests; CI (GitHub Actions) runs both against a
Postgres 16 service container on Python 3.12 with `pip install -e
".[dev]"` (the `dev` extra carries pytest **and** numpy — the accelerated
HNSW path is exercised in CI, not just locally). Local command:

```bash
cd /c/Users/psere/hermes-mnemosyne && uv run python -m pytest -q
```

**Where to look when.**

| Symptom | Subsystem to check |
|---|---|
| recall returns text hits only | embeddings availability (`embeddings.py`, ONNX runtime) |
| recall slow on first call after a write | graph rebuild (expected) — or stale `hnsw_cache` (compare `node_count`/`key_hash`) |
| a memory "disappeared" | it didn't — check supersession annotation (`superseded_by_id`) or near-dup flags |
| agent loops on the same query | loop layer: `recall_events` log, `haderach_state` verdict breakdown |
| identity feels absent in output | Loom: `haderach_loom` (pinned identity core), `HADERACH_LOOM` flag |
| stored belief served as fact | router gate: `HADERACH_ROUTER_GATE`, `HADERACH_USER_SOURCES` |
| a write came out as UNKNOWN source | commit gate: declare it in `HADERACH_EXTRA_SOURCES` |
| integrity anxiety | `python -m haderach verify` — full chain walk, `VERIFIED` or failing sessions |

---

## 10. References

Full citations (sycophancy benchmarks, HNSW, RRF, Gelembjuk, internal
prior work) and per-component detail live in
[ARCHITECTURE.md](ARCHITECTURE.md) §References and
[README.md](../README.md) §References. Design specs for the Loom and
loop/novelty subsystems: `docs/superpowers/specs/`.
