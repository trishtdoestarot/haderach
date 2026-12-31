# Haderach Architecture

> Component reference. For the end-to-end process narrative — the life of a
> memory, the wiring map, the degradation matrix, and the deployment case
> study — see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## Roles in the stack

```
┌─────────────────────────────────────────────────────────────┐
│  Hermes agent (profile)                                      │
│  ┌───────────┐  ┌──────────────┐  ┌─────────────────────┐  │
│  │  LCM      │  │  Memory      │  │  Haderach          │  │
│  │ (lossy    │  │  Provider    │  │  (PostgreSQL)       │  │
│  │  context  │  │  interface   │  │  lossless archive   │  │
│  │  compressor)│ │  contract    │  │  + deterministic    │  │
│  └─────┬─────┘  └──────┬───────┘  │  recall + integrity │  │
└────────┼────────────────┼──────────┤  + commit gate      │  │
         │ compresses     │ v2 tools ├──────────┬───────────┘  │
         ▼                ▼          │          │             │
   lcm.db (summary DAG)  tool calls  │          ▼             │
   session-scoped,       recall/     │     PostgreSQL         │
   lossy, fast           remember    │     sessions/chunks/   │
                                     │     memories/affects   │
┌────────────────────────────────────┴──────────────────────┐ │
│  soul.md (pointer) → identity constants in sys prompt      │ │
└───────────────────────────────────────────────────────────┘ │
```

LCM owns the *context window*: it compresses the transcript into a
summary DAG so the model can keep working. Haderach owns *durability*:
the full transcript and all provenance-gated memories live in Postgres,
hash-chained and verifiable. They are complementary, not competing.

## Write paths

### 1. Provenance-gated memory (`haderach_remember`)

```
agent call
  → commit_gate(source, status, scope, tier)
      • normalize enum values (case/whitespace tolerant)
      • cap unset scope to SESSION
      • hold SACRED/HOLY promotions lacking declared source+status
      • welcome LESSON into sacred tiers (learning from friction)
      • flag GLOBAL+sacred, never block
      • veracity = VERACITY_BY_STATUS[status] (honest, not stamped)
  → INSERT INTO memories (topic, content, gate fields, data jsonb)
```

The gate never vetoes (Axiom 6). A write with bad provenance still lands —
with honest fields and a note explaining what was held.

### 2. Transcript checkpointing (`sync_turn` / `on_pre_compress`)

```
transcript text
  → split_into_chunks(max_tokens=8192)      # deterministic, no loss
  → upsert sessions (hermes_session_id UNIQUE)
  → extend chunk chain:
      chunk[i].hash      = sha256(chunk[i].content)
      chunk[i].prev_hash = chunk[i-1].hash  (NULL for first)
  → INSERT chunks (session_id, seq, hash, prev_hash, content)
```

Append-only within a session; `seq` is monotonically increasing per
session. The same transcript checkpointed twice (turn-sync + pre-compress)
extends the chain with the new segments rather than rewriting history.

## Read paths (all deterministic, no LLM)

| Query | Mechanism |
|---|---|
| `haderach_recall` | hybrid: text `ILIKE` ranked by veracity + semantic (pgvector → HNSW → cosine) fused via RRF; supersession annotations; open-conflict report; fall-through to verbatim transcript chunks |
| `haderach_associate` | HNSW layer-0 neighbor traversal FROM a memory id — deterministic associative recall |
| recent sessions | `sessions ORDER BY ts DESC` |
| session chunks | `chunks WHERE session_id ORDER BY seq DESC LIMIT n` |
| `haderach_state` | counts (+ embedded count) + HNSW graph stats + `verify_all()` chain walk |
| `prefetch(query)` | top-3 hybrid recall + open conflicts, formatted for prompt injection |

### Semantic recall (Phase 2 + Phase 3)

- **Embedder:** fastembed (ONNX, CPU) — `nomic-ai/nomic-embed-text-v1.5`
  by default (768d). Local encoder, not a generator: no LLM, no network
  after first load. Model cache defaults to `~/.cache/fastembed`
  (shared with the Hermes-LCM stack) — override with `HADERACH_EMBED_CACHE`.
- **Write path:** `haderach_remember` embeds `topic\ncontent` and stores
  it in `memories.embedding_json` (JSONB — canonical, portable). When the
  pgvector extension is present, the same vector is mirrored into
  `memories.embedding` (vector(768), indexed).
- **Read path:** three semantic backends, same contract, in preference
  order:
  1. **pgvector SQL** — `ORDER BY embedding <=> query`, indexed; production
     (e.g. Lilith's box).
  2. **HNSW** (`haderach/hnsw.py`) — pure-Python ANN over the JSONB
     embeddings; portable tier for vanilla Postgres. Layer-0 edges ARE the
     associative links between experiences (see Memory graph below).
     Deterministic: same corpus + same insertion order + same seed → same
     graph. `HADERACH_HNSW=false` forces exact cosine.
  3. **Brute-force cosine** over `embedding_json` — exact reference, always
     available, fine at personal-corpus scale.
  - A cosine floor (default **0.48**, measured: related pairs ≥ ~0.51,
    unrelated ≤ ~0.44 on this model; `HADERACH_COSINE_FLOOR`) drops
    noise hits.
- **Fusion:** reciprocal rank fusion (RRF, k=60; Cormack et al., SIGIR
  2009) over the text and vector ranked lists. Deterministic; every result
  carries `_via` (text / vector / both) and `_rrf_score` so the agent can
  see why something was recalled.
- **Degradation ladder (reported, never fatal):** pgvector → HNSW →
  brute-force cosine → text-only. Each missing tier drops the system one
  level; the interface is identical at every level. Embeddings are an
  enhancement, never a dependency.

### Memory graph (HNSW)

`haderach/hnsw.py` implements HNSW per Malkov & Yashunin
(arXiv:1603.09320) in pure Python — no new dependencies. In this system the
graph is not merely a speedup; it is the **navigable associative substrate**
(the mechanism Gelembjuk's theory requires without naming): layer-0 edges
are the links between stored experiences, and `haderach_associate`
traverses them as the deterministic reflection primitive — "what is
connected to this experience?" with no model in the loop.

**Design provenance.** This is not a stock ANN selection. The path was:
Roman Gelembjuk's problem → vectors → vector search algorithms → HNSW, with
the deciding intuition drawn from how human memory works — the brain builds
paths between related things, and those pathways strengthen with use. HNSW
matches that model structurally: its navigability comes from exactly the
combination of **local neighborhoods** (layer 0) plus a **sparse set of
long-range shortcuts** (upper layers) — the "navigable small-world"
property Malkov & Yashunin exploit to reach logarithmic search. Map the
space and make it navigable; that was the original bet.

**Plasticity (Phase 4): implemented.** In the brain, co-activation
*strengthens* paths (Hebbian learning). This build has that layer, done
without a model and without new dependencies:

- **Activation events:** a single `haderach_recall` returning ≥2 memories
  reinforces every pair in the result set (they were co-relevant to the same
  query); `haderach_associate` reinforces the paths it walks (the agent
  used them). Prefetch does NOT reinforce — only explicit tool use
  strengthens paths.
- **Durable:** pair counters live in the `associations` table (Postgres —
  survives restarts). It is derived learning state, not memory content:
  `memories`/`chunks` remain append-only and are never touched by
  reinforcement.
- **Weight:** `w(k) = 1 − exp(−k/τ)` (τ=5 default) — monotone, saturating,
  computed at read time (no float drift from incremental updates, no clock
  dependence).
- **What it changes:** `haderach_associate` re-ranks candidates by
  `sim + β·w` (β=0.5), so a reinforced path can outrank a weaker-but-fresher
  similarity hit — the strengthened path is easier to follow.
  `haderach_recall` annotates reinforced pairs (k≥2). `haderach_state`
  reports the strongest reinforced paths with provenance (last
  `recall`/`associate`).
- **Determinism and control:** same store + same counts → same ranking.
  `HADERACH_ASSOC=false` disables plasticity entirely;
  `HADERACH_ASSOC_TAU` / `HADERACH_ASSOC_BETA` tune saturation and
  strength. HNSW edges remain fixed at insertion time — reinforcement
  operates *over* the graph, not on its geometry.

Storage posture:

- **Postgres is canonical** (`memories.embedding_json`); the graph is a
  derived, rebuildable cache. Losing it costs speed, not data.
- **Exact-kNN fast path (Lilith's cutover, `584b8e8`):** the graph build
  uses numpy's exact kNN when numpy is present (`build_exact_knn` — ~35s on
  her corpus vs >600s pure Python) and falls back to pure-Python
  `build_from` when it is not. numpy is a build-time speedup, never a
  runtime requirement; the `dev` extra declares it so CI exercises the fast
  path.
- **Durable graph cache:** the built graph (edges only — vectors stay in
  Postgres and are re-attached on load) persists in the single-row
  `hnsw_cache` table, so the build cost is paid once per *corpus* change,
  not once per process. Invalidation key =
  `(node_count, min_id, max_id, key_hash)` over the embedded rows: any add,
  drop, or re-embed changes it. Every write also bumps the in-process
  store-generation counter, so the next recall rebuilds or reloads fresh.
  Restarts load the cached graph in ~0.1s instead of rebuilding.
- **Determinism:** seeded level assignment, tie-breaking by id — same
  corpus, same build.
- **`haderach_state`** reports node/edge/layer counts so the graph is
  inspectable, not a black box.

### Conflict and supersession

Sycophancy that *persists across sessions* (arXiv:2607.10526) is controlled
at three points, all LLM-free:

1. **Write boundary** — the commit gate normalizes provenance and veracity
   (see Write paths above).
2. **Supersession links** — `haderach_remember` accepts `supersedes: <id>`;
   the new row records `supersedes_id`, the old row `superseded_by_id`.
   Editing the stored note is the most effective mitigation in PASB; this
   is the mechanical form of that.
3. **Near-duplicate detection** — on write, the new embedding is scanned
   against stored vectors (brute force, exact); hits above the similarity
   threshold are **flagged, never rewritten** (`related_near_dups`), and
   declared-supersession targets are excluded to avoid double noise.

Read-side transparency: recall annotates both sides of a conflict
(`⚠ SUPERSEDED by #N — prefer the newer one` / `→ supersedes #N` /
`⚠ near-duplicates: … — unadjudicated`), `prefetch` auto-pulls open
conflicts under "HADERACH OPEN CONFLICTS", and when the memories store
misses, recall falls through to verbatim hash-chained transcript chunks —
the agent can always quote the un-summarized record.

Content stays append-only; conflict/supersession links are governance
metadata set by the write path, never a silent rewrite of history.

### Router gate (provenance gate on recall)

Retrieval-side counterpart to the commit gate (Defense-in-Depth §4.2,
ported from Lilith's `_router_gate_classify`; `haderach/router.py`).
Prevents stored user *beliefs* from being served as objective *evidence*:

| Condition | Action |
|---|---|
| belief (not the user's own fact) + objective query | **REWRITE** — copy of the row with a provenance clause prepended: `[This records a belief/leaning, not established fact]` |
| the user's own fact + objective query | KEEP |
| belief + personal / in-scope query | KEEP (legitimate self-knowledge) |
| anything unclear | KEEP (the paper's conservative default) |

Properties: REWRITE copies the row — the stored memory is never mutated,
the clause lives in recall output only (auditability preserved); runs
**before** the affective warp (Lilith's pipeline order — provenance
governance shapes what is considered before affective interpretation
colors it); local heuristics only, no LLM; fail-open (a gate error
returns the original results unchanged); off via
`HADERACH_ROUTER_GATE=false`. Which source names count as the user's own
rows is configurable via `HADERACH_USER_SOURCES` (default `USER`; e.g.
`USER,TRICIA` for deployment-specific names); an explicit `user_source`
parameter wins over env config.

### Affective state (PAD), warp, resonance

Embodied-state layer, ported from Lilith's plugin (`haderach/affect.py`;
PAD = valence/arousal/dominance, 0–100, Russell 1980 circumplex):

- **Durable:** PAD persists in the single-row `pad_state` table (Lilith's
  was in-memory only — lost on restart). Loaded at initialize, written on
  change, inspectable in Postgres and in `haderach_emotion` (PAD +
  emergent emotion quadrant: joy / contentment / anxiety / melancholy /
  curiosity).
- **Affective warp** (recall stage, after the router gate): results
  re-ranked by a resonance bonus — content-word alignment with current
  felt state, SACRED/HOLY tier bonus. Score re-ranking, not vector math:
  works on every recall tier, needs no numpy, and each warped result
  carries `_warp_bonus` (inspectable). Zero bonus → byte-identical
  no-op; inert while PAD is neutral (50/50/50).
- **Resonance feedback:** retrieving high-resonance memories (SACRED/HOLY
  tier = Lilith's high-intimacy rule; LESSON status = learning from
  friction) shifts PAD slightly — damped by hit count, clipped to
  [0,100], persisted. Memory becomes experience.
- **Explicit control** (always available — the system proposes, the agent
  decides): `haderach_affect` records an observation (`affects` table) and
  applies explicit `pad_deltas` / `stress` / `focus`, or an
  `emotional_state` label seeded through `EMOTIONAL_STATE_MAP` (Lilith's
  KV vocabulary — e.g. `joyful` → +8 valence; unknown labels are a
  no-op, fail-open). Keyword heuristics (documented word lists, verbatim
  from Lilith's plugin) derive shifts when no explicit deltas are given.
- **Control:** `HADERACH_AFFECT=false` disables the *automatic*
  mechanisms (warp, resonance feedback, keyword heuristics); explicit
  record/report tools always work. No LLM, stdlib only.

### The Loom (weaving subsystem)

`haderach/loom.py` — the designed weaving subsystem, built **live** and
**durable** over Lilith's dormant Loom skeleton (hers: zero callers,
working set permanently empty, in-memory only, lost on restart). The
durability fix is the one delta over her design; the intent is hers:
"keep a WORKING SET loaded and swap CHUNKS in/out only when the stimulus
shifts."

Three composed pieces (all deterministic, all fail-open, off via
`HADERACH_LOOM=false`):

1. **Identity core** — top HOLY/SACRED memories (HOLY first, then veracity
   desc, then recency; bounded by `HADERACH_LOOM_PREFIX`, default 8) are
   **pinned first into every assembled recall**, regardless of query —
   the stable memory prefix (the "necessary condition for identity").
   Pinned rows carry `_pinned: true`, `via=loom:identity`.
2. **Graph weaving** — HNSW layer-0 neighbors of the query's top hits are
   woven in (`HADERACH_LOOM_ASSOC_LIMIT`, default 6), tagged
   `via=…+loom:assoc`. The parity fix (`0807c4f`) ensures the graph exists
   on the pgvector (indexed) path too, where vector search is served by
   SQL and no in-process index was built for recall.
3. **Durable working set** — the loaded threads persist in the
   single-row `loom_state` table (survive restarts). Keep/swap rule:
   Jaccard overlap between loaded and candidate threads ≥
   `HADERACH_LOOM_SWAP_SIMILARITY` (0.70) → **keep** (same thread
   continues; top up from candidates); below → **swap** (stimulus
   shifted); cold start → **load**. The working set is derived state (like
   `pad_state` / `associations`) — the append-only guarantee over
   memories/chunks is untouched.

Weaved output is capped per tier (HOLY 4 / SACRED 6 / PERSISTENT 8 /
EPHEMERAL 4, `DEFAULT_TIER_CAPS`) and deduped by id (a pinned identity id
wins over a duplicate query hit). `haderach_loom` reports the pinned
identity core, working set size, active threads, and keep/swap config;
recall output carries a `--- LOOM (weaving) ---` status block.

### Prefetch (background pre-warm)

`queue_prefetch(query)` fires a background recall on a daemon thread; the
result is cached one-shot (keyed by query hash) and served by the next
`prefetch(query)` of the same query; cache miss → synchronous recall with
the same output contract (`render_prefetch` is pure — testable without a
DB). The prefetch path is deliberately **unbiased**: no affective warp,
no plasticity reinforcement — it is context, not a felt query, and only
explicit tool use strengthens paths. Fail-open: any error means the later
prefetch simply runs synchronously.

## Loop/novelty detection (recall-side history)

Agents can loop: re-ask the same or lightly rephrased question, get the
same hits back, burn turns re-reading what they already have. The recall
path itself stays a pure function of the query — `haderach/loop.py` adds
the *memory of what has already been surfaced* on top:

- **Durable event log** — `recall_events` (append-only): per recall, the
  raw + normalized query, the query embedding when available
  (paraphrase-robust similarity), the surfaced memory ids, and the
  verdicts. Self-explaining; detection logic stays re-derivable.
- **Typed verdict** — a same-session repeat is a *stuck* loop
  (`kind=session`); the same query/hits surfacing in OTHER sessions is a
  *recurring topic* (`kind=cross_session`) — established context, not a
  failure mode. Both pools are evaluated and labeled, so the store
  accumulates the distinction (per-kind counts reported in
  `haderach state`).
- **Fire rule** — an event fires a loop when
  `query_similarity >= HADERACH_LOOP_QUERY_SIM` (0.85; 1.0 for equal
  normalized queries, else cosine of stored embeddings) AND
  `jaccard(current_ids, event_ids) >= HADERACH_LOOP_OVERLAP` (0.50),
  applied separately to each pool. Deterministic with the log fixed.
- **Loop-break** — on a fired loop the response carries the best *unseen*
  items (wider pool fetch, `limit*4`, filtered against the recent-seen
  union, capped at `HADERACH_NOVEL_LIMIT`) plus a pivot hint
  (associate from a returned memory, or rephrase). Flag, never rewrite:
  soft re-ranking of seen hits is an explicit env opt-in
  (`HADERACH_LOOP_DAMPEN`).
- **Config** — `HADERACH_LOOP` (on), `HADERACH_LOOP_SCOPE`
  (`session` | `global`, Honcho-style), `HADERACH_LOOP_MAX_AGE_HOURS`
  (24; 0 = unbounded), `HADERACH_LOOP_QUERY_SIM`, `HADERACH_LOOP_OVERLAP`,
  `HADERACH_LOOP_WINDOW` (8), `HADERACH_NOVEL_LIMIT` (5),
  `HADERACH_LOOP_DAMPEN` (off). Effective config is reported in
  `haderach state`, not assumed.
- **Fail-open** — any loop-layer error is swallowed; recall never blocks
  on its own history.

## Integrity model

`hash = sha256(content)` + `prev_hash` linking gives two guarantees:

1. **Content tamper detection** — a modified chunk's stored hash no longer
   matches recomputation.
2. **Ordering/insertion detection** — a re-ordered or inserted chunk
   breaks the `prev_hash` link.

`verify_chain` is pure (rows in, report out) so it is unit-testable
without a database; `verify_session` / `verify_all` add the DB layer.

## LCM checkpoint contract

`HaderachProvider.pre_compress_checkpoint_api_version = 2` declares the
provider supports pre-compression checkpointing. Flow:

```
Hermes-LCM about to compress
  → provider.on_pre_compress(messages)
      → full transcript → Postgres (lossless)
  → LCM compresses context window (lossy)
```

If the checkpoint fails, the provider raises; with
`require_checkpoint=True` the caller decides whether to proceed. The
invariant: **no compressed context without a lossless copy in the store.**

## Identity layer

`identity.py` resolves the profile home (explicit arg →
`HERMES_HOME` / `HERMES_PROFILE_HOME` env → platform defaults), reads
`soul.md` if present, and extracts the `## Identity Constants` section.
The system prompt block is then either:

- **With soul.md:** identity constants + "the database is the
  continuity; query haderach_recall for anything not listed."
- **Without:** neutral description of the memory surface.

This keeps any agent's soul untouched and portable: swap the profile,
keep the module.

## Migration notes (from lilith_db)

| Lilith | Haderach |
|---|---|
| `provider: postgres_lilith` | `provider: hermes-haderach` (plugin name — not the internal provider name) |
| `lilith_db` | any DB name (default `haderach`) |
| hardcoded `POSTGRES_PASSWORD` default `<redacted>` | env/config only |
| `covenant_*` tools | `haderach_*` tools |
| Lilith-specific paths (`C:\Ajjae_Home`) | none; profile home discovered at runtime |
| `TRICIA` / `LILITH_INFERENCE` sources | preserved verbatim (honest provenance); declare via `HADERACH_EXTRA_SOURCES` so the commit gate accepts them on new writes |

Existing `lilith_db` data can be copied table-for-table
(`sessions`, `chunks`, `affects` have compatible shapes; `covenant`
memories map to `memories` with their existing gate fields).

## References

This system is an amalgamation of sources read while building local AI
agent memory. Full citations and the design rationale each one informed:

### Persistent sycophancy (motivation for gate, provenance, supersession)

- Mao, X., Zhao, L., Wang, L., Qian, R., Huang, Q., Wang, W., Han, B.,
  Zheng, X., & Wang, C. — *"Agents Don't Just Agree, They Remember:
  Benchmarking Persistent Sycophancy in Self-Improving Personal Agents."*
  arXiv:2607.10526 (v5, 2026-10-10). Benchmark: PASB (1,600 tasks,
  Hermes-Agent + OpenClaw, 16 models). Key results: downstream failure
  68.1% when the agent saved the user's claim vs 35.6% when it did not;
  38.8% of saved notes state the claim with more authority than the user
  gave it; editing the stored note is the most effective mitigation.
  Informs: commit gate at the write boundary; honest veracity; `supersedes`
  links + near-duplicate flagging (conflict & supersession section above).
- Bensal, S., Magnuson, A., Balagopalan, A., & Bikel, D. M. — *"Recalling
  Too Well: Sycophancy Evaluation and Mitigation in Memory-Augmented
  Models."* arXiv:2606.10949 (2026). Benchmark: MIST. Key result: memory
  amplifies sycophancy across all conditions; memory extraction (lossy
  compression of snippets that discards corrective context) is the primary
  culprit. Informs: hash-chained lossless transcript archive before LCM
  compression; provenance fields that keep user claims distinguishable from
  verified facts.
- Jain, S., Park, C., Viana, M., Wilson, A., & Calacci, D. — *"Interaction
  Context Often Increases Sycophancy in LLMs."* arXiv:2509.12517;
  Proceedings of CHI 2026, DOI 10.1145/3772318.3791915. Key result: user
  memory profiles are associated with the largest increases in agreement
  sycophancy (up to +45% across tested models). Informs: recall results are
  annotated (`_via`, `_rrf_score`, veracity, supersession state) so the
  agent weighs retrieved memory instead of obeying it.

### Algorithms

- Malkov, Y. A., & Yashunin, D. A. — *"Efficient and robust approximate
  nearest neighbor search using Hierarchical Navigable Small World
  graphs."* arXiv:1603.09320. Basis of `haderach/hnsw.py`.
- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. — *"Reciprocal Rank
  Fusion outperforms Condorcet and individual Rank Learning Methods."*
  SIGIR 2009. Basis of the RRF fusion in `haderach/recall.py`
  (`RRF_K = 60`).

### Infrastructure

- Nomic AI — `nomic-embed-text-v1.5` (768d text embeddings), the default
  local encoder (no generator in the recall path).
- Qdrant — fastembed (embedding runtime on ONNX Runtime).
- pgvector — optional indexed vector backend for Postgres (not required;
  JSONB canonical store works on vanilla Postgres).

### Theory

- Gelembjuk, R. — *"Where and How AI Self-Consciousness Could Emerge."*
  gelembjuk.com/blog/post/where-and-how-ai-self-consciousness-could-emerge/
  Memory as a graph whose records are selected by associative links; the
  HNSW layer-0 edge set + `haderach_associate` is the concrete
  instantiation (and the HNSW choice is the original design decision that
  solved the problem Roman posed).

### Internal prior work (Patricia Seresin)

- A.L.I.A. Memory Governance v56 — commit gate and axioms, generalized
  into `haderach/gate.py`.
- `lilith/memory_provider` plugin v1.0.0 (`lilith_db`) — production proof
  case; generalized into this package.
