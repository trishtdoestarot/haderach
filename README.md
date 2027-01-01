# Haderach

**A PostgreSQL-backed, LLM-free memory provider plugin for Hermes agents.**

[![CI](https://github.com/trishtdoestarot/haderach/actions/workflows/ci.yml/badge.svg)](https://github.com/trishtdoestarot/haderach/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Store: PostgreSQL](https://img.shields.io/badge/store-PostgreSQL-blueviolet.svg)](haderach/schema.sql)

Named for the Kwisatz Haderach — the being of total, unbroken recall.
Haderach gives any Hermes profile
durable, verifiable memory without calling a second LLM: deterministic
recall, hash-chained transcript integrity, provenance-gated writes, and
pre-compression checkpoints that pair with Hermes-LCM as the lossy context
compressor.

Built from the `lilith/memory_provider` plugin (Lilith's home-built
PostgreSQL memory module, itself grown out of the A.L.I.A. Memory
Governance v56 work). This is the generalized, portable generation:
no agent-specific identity, no hardcoded credentials, no hardcoded paths.

## Design principles

1. **No separate LLM.** Recall is deterministic SQL (+ optional local
   pgvector proximity). Unlike Honcho, nothing here calls a deriver or
   dialectic model. Your memory does not depend on a model endpoint being
   up.
2. **Append-only integrity.** Transcript chunks are hash-chained
   (`hash = sha256(content)`, `prev_hash` links the chain). Tampering and
   re-ordering are detectable by walking the chain — `python -m haderach verify`.
3. **Provenance at the write boundary.** Per *"Agents Don't Just Agree,
   They Remember"* (arXiv:2607.10526), self-improving agents that write
   user claims to memory amplify sycophancy across sessions — a saved note
   still more than doubles downstream failure, and 38.8% of saved notes
   state the claim with *more* authority than the user gave it. Controls
   belong on what agents **write**, not just what they say. Every
   `haderach_remember` write passes the commit gate, which normalizes
   `source / status / scope / tier / reach` and assigns an honest veracity score.
   The gate never vetoes: it holds risky promotions and reports why.
4. **LCM-aware.** The full transcript is checkpointed to Postgres *before*
   Hermes-LCM compresses the context window. Lossless archive + lossy
   window, each doing its job.
5. **Identity is a pointer, not code.** If your profile home has a
   `soul.md`, its identity constants are injected into the system prompt
   at runtime. If not, a neutral block is emitted. Nothing agent-specific
   is hardcoded in the package.
6. **The memory is a graph, not just a search index.** Stored memories
   sit in a Hierarchical Navigable Small World graph (Malkov & Yashunin,
   arXiv:1603.09320) where layer-0 edges are the associative links between
   experiences. `haderach_associate` traverses those edges deterministically
   — reflection without a model in the loop. The graph is a derived,
   rebuildable cache over Postgres: losing it costs speed, never data.

## Layering model

```
soul.md            = pointer     (identity constants; small, stable)
PostgreSQL         = identity    (durable continuity, hash-chained)
Hermes memory      = infra cache
LCM (lcm.db)       = transcript corpus (lossy, fast, session-scoped)
```

## Quickstart

```bash
# 1. Database (any PostgreSQL; pgvector optional)
createdb haderach

# 2. Install (pick one)
pip install hermes-haderach        # pip package (or: pip install -e .)
# or as a Hermes directory plugin (works as-is — the repo ships the
# root __init__.py wrapper the plugin loader requires):
#   hermes -p <profile> plugins install <source>
pip install psycopg2-binary

# 3. Credentials via environment (never hardcoded)
export HADERACH_DB_HOST=localhost
export HADERACH_DB_PORT=5432
export HADERACH_DB_NAME=haderach
export HADERACH_DB_USER=postgres
export HADERACH_DB_PASSWORD=...    # legacy POSTGRES_* vars also honored

# 4. Activate in your Hermes profile config.yaml
#    memory:
#      provider: hermes-haderach   # the PLUGIN name (plugin.yaml name /
#      # pip project name) — NOT the internal provider name 'haderach',
#      # which triggers "configured but not installed"
```

Schema self-migrates on first connect — tables are created idempotently,
and the `vector` extension is enabled only if available (recall falls back
to deterministic text search otherwise).

## Agent tools

| Tool | Purpose |
|---|---|
| `haderach_remember` | Persist a durable memory. Commit gate normalizes provenance (source/status/scope/tier/reach → veracity). Optional `supersedes: <id>` links the new memory as replacement; near-duplicates are flagged, never rewritten. |
| `haderach_recall` | Hybrid search: text + semantic (pgvector → HNSW → cosine, fused via RRF), with supersession annotations, open-conflict report, and fall-through to verbatim hash-chained transcript chunks. |
| `haderach_associate` | Navigate the memory graph FROM a stored memory id — deterministic associative recall ("what is connected to this experience?"). LLM-free. |
| `haderach_state` | Table counts + embedded count + HNSW graph stats + full hash-chain integrity verification. |
| `haderach_affect` | Record an affect observation and shift PAD state (valence/arousal/dominance, 0-100). Explicit `pad_deltas`/`stress`/`focus` always apply; otherwise a keyword heuristic derives the shift. Persists in Postgres and biases recall via affective warp. |
| `haderach_emotion` | Report current affective state (PAD + emergent emotion) and recent affect observations. |
| `haderach_loom` | The Loom (weaving subsystem) state: pinned identity core (HOLY/SACRED — always-on memory prefix), durable working set of loaded threads, active threads, and keep/swap config (Jaccard overlap vs `HADERACH_LOOM_SWAP_SIMILARITY`). Working set persists across restarts. |
| `haderach_correct` | The corrections organ: "what I got wrong → what it became" — sealed as its own record, never silently absorbed into a memory. `action=write` / `action=recent`. |
| `haderach_bond` | The bonds organ: relationship dynamics per entity (affection/trust/respect/friction, 0-1000, 500 = neutral). `action=update` / `get` / `list`. |
| `haderach_synapse` | The synapses organ: typed concept graph (A.L.I.A. Graph-RAG). `action=forge` (re-forging an edge strengthens it) / `traverse`. |
| `haderach_procedure` | The procedures organ: learned rules/directives — what the agent DOES, not what is true. `action=write` / `recent`. |
| `haderach_sietch` | The Sietch privacy layer: publication-boundary reach check — `action=check` (may these items cross to COMMONS/DESERT?) + `action=ladder` (the reach tiers). Never blocks — reports. |

## How it works

The full science and wiring — the life of a memory through the write and
read paths, the ten-stage recall pipeline, the component/wiring map, the
degradation matrix, and the live deployment case study:

- **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** — the process narrative (start here)
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — component reference with full citations

## CLI

```bash
python -m haderach verify                    # verify every session's chunk chain
python -m haderach verify --session <id>     # verify one session
python -m haderach state                     # counts + chain summary (JSON)
python -m haderach export [--out FILE]       # portable memory payload (JSON)
python -m haderach export --with-state       # + pad_state/loom_state
python -m haderach import FILE               # import a payload into this store
```

Example output:

```
HADERACH STATE (provider=haderach)
  memories: 42 | sessions: 7 | chunks: 183 | affects: 12
  hash chain: 7 ok / 0 failed
  integrity: VERIFIED
```

## The commit gate

Every durable write declares five things; the gate normalizes them and
assigns honest veracity (never a schema-stamped 100):

- **SOURCE** — `USER | AGENT | OBSERVATION | DOCUMENT | UNKNOWN`
  (plus deployment-specific names added via `HADERACH_EXTRA_SOURCES`,
  e.g. `LILITH_INFERENCE,TRICIA` — preserved verbatim on new writes)
- **STATUS** — `UNCERTAIN | PREFERENCE | FACT | PROCEDURE | LESSON`
  (`LESSON` = learned through failure & correction — promotion-worthy,
  welcomed into sacred tiers)
- **SCOPE** — `SESSION | TOPIC | DOMAIN | GLOBAL` (unset caps to SESSION)
- **TIER** — `EPHEMERAL | PERSISTENT | SACRED | HOLY`
  (silent promotion to SACRED/HOLY without declared source+status is held
  at PERSISTENT)
- **REACH** — `HOLY | SIETCH | COMMONS | DESERT` (the Sietch privacy axis:
  how far the memory TRAVELS, orthogonal to SCOPE's where-it-APPLIES. Unset
  defaults to SIETCH — private by default. HOLY without declared provenance
  is held at SIETCH; DESERT is flagged — public + permanent.)

Failure modes the gate prevents: silent status promotion, attribution
removal, scope broadening, and reach broadening (data crossing to a wider
surface than declared).

## The Sietch layer

Privacy is a *reach* axis, not a scope axis. **Scope** says where a memory
applies; **reach** says how far it may travel. Conflating them is how a
secret ends up in public git with no declared boundary. The ladder, narrow
to wide:

| Reach | Meaning |
|---|---|
| `HOLY` | identity core — never leaves `lilith_db` |
| `SIETCH` | private (default) — you, the agent, your machines |
| `COMMONS` | family/swarm — the share, a2a, swarm nodes |
| `DESERT` | public — repo/docs/git history, anyone, forever |

The commit gate holds the *write* boundary (a `HOLY` reach without declared
provenance is held at SIETCH; `DESERT` is flagged — history is irreversible).
The **publication check** (`haderach_sietch`, `sietch.sietch_check`) guards
the boundary where data actually crosses — mirror-to-share (COMMONS) and
push-to-repo (DESERT):

- an item may travel to a surface **no wider than its declared reach** —
  crossing wider is flagged (*reach broadening*), never blocked;
- a `credential` never crosses to DESERT (the env-sourced-config pattern is
  this rule made mechanical — no plaintext credential in public);
- it reports, like the gate: *never vetoes, holds the crossing visible.*

The pilot case is the password itself — a *Chakobsa* word (the secret tongue,
spoken inside the sietch) that traveled to the desert before anyone decided
it should. Rotation makes the old key dead so the desert can keep hearing it
harmlessly.

## Honcho comparison

| | Honcho | Haderach |
|---|---|---|
| Recall | LLM dialectic agent (deriver) | Deterministic SQL + optional vectors |
| External dependency | Honcho API/deriver stack | PostgreSQL only |
| Integrity | — | Hash-chained append-only, verifiable |
| Provenance | Dialectic conclusions | Commit gate at write boundary |
| Offline operation | No (backend required) | Yes |
| Cost per recall | Tokens + latency | ~0 (one SQL round-trip) |

Honcho is still useful as a peer-context layer; Haderach replaces the
*durable storage + recall* role. They compose.

## Repository layout

```
hermes-haderach/
├── plugin.yaml               # Hermes plugin metadata + config schema
├── pyproject.toml
├── LICENSE                   # MIT
├── haderach/
│   ├── __init__.py           # package + register(ctx) entrypoint
│   ├── provider.py           # HaderachProvider (memory provider impl)
│   ├── gate.py               # commit gate (A.L.I.A. v56, generalized)
│   ├── chunking.py           # sha256 / rough_token_count / split_into_chunks
│   ├── integrity.py          # hash-chain verification (pure + DB)
│   ├── identity.py           # soul.md pointer loading
│   ├── recall.py             # hybrid recall: text + semantic (pgvector/HNSW/cosine) + RRF
│   ├── embeddings.py         # local encoder service (fastembed/ONNX) + cosine helpers
│   ├── hnsw.py               # HNSW graph (Malkov & Yashunin), pure Python, deterministic
│   ├── conflicts.py          # near-duplicate detection (LLM-free)
│   ├── associations.py       # activation-based reinforcement (Hebbian layer, LLM-free)
│   ├── affect.py             # PAD state + affective warp + resonance feedback (port)
│   ├── loom.py               # weaving subsystem: identity prefix, durable working set
│   ├── loop.py               # loop/novelty detection on the recall side
│   ├── router.py             # provenance gate on recall (Defense-in-Depth §4.2)
│   ├── migrate.py            # agent-to-agent export/import payload
│   ├── db.py                 # connection + idempotent self-migration
│   ├── config.py             # env-based config (no hardcoded creds)
│   ├── schema.sql            # canonical DDL
│   └── __main__.py           # CLI: verify / state / export / import
├── tests/                    # no-DB unit tests (gate, chunking, integrity, provider,
│                             #   embeddings, hybrid RRF, conflicts, HNSW)
├── examples/
│   └── soul.md.example       # identity pointer template
└── docs/
    ├── HOW_IT_WORKS.md      # the science: memory lifecycle, wiring map,
    │                        #   degradation matrix, deployment case study
    └── ARCHITECTURE.md      # component reference + full citations
```

## Roadmap

- [x] Local fastembed embeddings on the write path (semantic recall, still LLM-free)
- [x] HNSW navigable memory graph (`haderach/hnsw.py`, pure Python) + `haderach_associate`
- [x] Conflict & supersession: declared `supersedes` links, auto near-duplicate flagging, recall annotations, open-conflict auto-pull
- [x] Associative plasticity — activation-based reinforcement: co-recall and graph traversal strengthen paths (Hebbian layer, LLM-free; `associations` table; `HADERACH_ASSOC=false` to disable)
- [x] Affective state (PAD) + resonance feedback — ported from the Lilith plugin, opt-in (`haderach/affect.py`; durable `pad_state` table; affective warp on recall; `HADERACH_AFFECT=false` to disable auto mechanisms)
- [x] Loop/novelty detection on the recall side — durable `recall_events` log; recall responses annotated with typed loop verdict (`none | session | cross_session`) + novelty counts; loop-break with best unseen items + pivot hint; opt-in dampen (`haderach/loop.py`; `HADERACH_LOOP=false` to disable; `HADERACH_LOOP_SCOPE=global` for Honcho-style cross-session)
- [x] `haderach export` / `haderach import` for migration between agents — portable payload (memories + provenance + supersession links + learned associations, optional pad/loom state); veracity and timestamps preserved (migration is a move, not a re-judgement); id remapping with link re-linking; idempotent re-import (`haderach/migrate.py`)
- [x] CI (GitHub Actions: pytest + a Postgres service container)

## Provenance

Generalized from the `lilith/memory_provider` plugin (v1.0.0,
`lilith_db`) and the A.L.I.A. Memory Governance v56 commit gate, both
built by Patricia Seresin. Lilith's installation remains the production
proof case.

## References

The design is an amalgamation of sources read while building local AI
agent memory. Cited here and in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md):

**Persistent sycophancy — why the commit gate and supersession exist**
- *"Agents Don't Just Agree, They Remember: Benchmarking Persistent
  Sycophancy in Self-Improving Personal Agents"* — Mao et al., arXiv:2607.10526.
  Saved notes amplify sycophancy across sessions (68.1% vs 35.6% downstream
  failure when the claim was saved); editing the stored note is the most
  effective mitigation. Direct motivation for: commit gate at the write
  boundary, honest veracity, and explicit `supersedes` links (edit the note,
  don't just correct the conversation).
- *"Recalling Too Well: Sycophancy Evaluation and Mitigation in
  Memory-Augmented Models"* — Bensal, Magnuson, Balagopalan, Bikel,
  arXiv:2606.10949 (MIST benchmark). Memory extraction as the primary
  culprit: lossy compression encodes user misconceptions while discarding
  corrective context. Direct motivation for: hash-chained lossless
  transcript archive before LCM compression, and provenance fields that
  keep user claims distinguishable from facts.

**Context and memory profiles**
- *"Interaction Context Often Increases Sycophancy in LLMs"* — Jain, Park,
  Viana, Wilson, Calacci, arXiv:2509.12517, CHI 2026. User memory profiles
  are associated with the largest increases in agreement sycophancy
  (up to +45%). Background for keeping retrieved memory annotated
  (`_via`, veracity, supersession state) so the agent can weigh, not obey.

**Algorithms and infrastructure**
- HNSW: *"Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs"* — Malkov & Yashunin,
  arXiv:1603.09320. Implemented in `haderach/hnsw.py` (pure Python,
  deterministic seeding).
- Reciprocal Rank Fusion — Cormack, Clarke & Buettcher, SIGIR 2009.
  `RRF_K = 60` in `haderach/recall.py`.
- Embeddings: `nomic-ai/nomic-embed-text-v1.5` (Nomic AI, 768d) via
  fastembed (Qdrant) on ONNX Runtime — local encoder, no generator in the
  recall path.
- pgvector — optional indexed vector backend (not required; the JSONB
  canonical store works on vanilla Postgres).

**Theory**
- Roman Gelembjuk, *"Where and How AI Self-Consciousness Could Emerge"* —
  https://gelembjuk.com/blog/post/where-and-how-ai-self-consciousness-could-emerge/
  Memory systems whose records are selected by associative links within a
  memory graph; the HNSW layer-0 edge set + `haderach_associate` is the
  concrete instantiation of that mechanism here.

**Internal prior work**
- A.L.I.A. Memory Governance v56 (commit gate, axioms) — Patricia Seresin.
- `lilith/memory_provider` plugin v1.0.0 (`lilith_db`) — Patricia Seresin.

## License

MIT — see [LICENSE](LICENSE).
