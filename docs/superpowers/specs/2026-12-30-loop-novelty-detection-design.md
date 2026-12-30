# Loop/Novelty Detection on the Recall Side — Design

Date: 2026-12-30
Status: proposed (pending approval)
Repo: hermes-haderach (phases 1–5 complete; this is the next roadmap item)

## Intent and why

Agents calling `haderach_recall` can loop: re-ask the same or a lightly
rephrased question, get the same hits back, and burn turns re-reading what
they already have. Today the store has no memory of *what has already been
surfaced* — the recall path is a pure function of the query. This feature
adds a durable recall-history layer so the system can (a) tell the agent
"this is a loop — you've seen these", (b) tell it what is genuinely new in
a result set, and (c) break the loop by offering the best *unseen* items.

Fills the remaining "loop/novelty detection on the recall side"
roadmap item in README.md. Portfolio-visible: it is the recall-side
counterpart to Phase 4's write-side plasticity.

Key distinction (per Tricia, 2026-12-30): a **same-session** repeat is a
"stuck" loop (agent circling the same question); the same query/hits
surfacing in **other** sessions is a *recurring topic* — established
context, not a failure mode. The system detects both pools, labels the
verdict by kind (`none | session | cross_session`), and stores the
distinction so haderach accumulates it (per-kind counts are
queryable/learnable, reported in `haderach state`).

## Goals

1. Durable `recall_events` log in Postgres (session, query, result ids,
   loop/novelty verdicts) — inspectable, exportable, consistent with the
   "database is the continuity" philosophy.
2. Every `haderach_recall` response annotated with honest fields:
   typed loop verdict (`none | session | cross_session`) + reasons,
   and novelty counts (n new / m already-seen).
3. Loop-break behavior (approach C): when a loop fires, the response
   additionally carries a `novel` section — the top-ranked items *not* in
   the recent-seen union — plus a pivot hint (associate / rephrase).
4. Opt-in soft re-ranking of already-seen hits (`HADERACH_LOOP_DAMPEN`).

## Non-goals

- No LLM anywhere in the path (invariant).
- No auto-suppression by default — commit-gate philosophy: flag, never
  rewrite. Damping is an explicit env opt-in.
- No scope *preference* knob: the system always evaluates both pools
  (same-session and other-sessions) and labels the verdict by kind.
  That is what lets haderach learn the difference — a config flag
  would have hidden one of the two signals.
- TTL/pruning of `recall_events`: deferred (personal-corpus scale; a
  follow-up if the table grows).

## Constraints

- Determinism: with the event log fixed, ranking and verdicts are pure
  functions of (query, store, log). The log itself is append-only.
- Local Postgres 17 (Windows), no pgvector: everything must work on
  vanilla Postgres (JSONB vectors, integer[] arrays).
- Existing invariants untouched: RRF fusion k=60, cosine floor 0.48,
  hash chain, gate never vetoes.
- Known env quirks: tool-text scrubber (no `password`+value patterns in
  tool text), pytest plugin disable already in pyproject addopts.

## Approaches considered

- **A. Recall-events log + annotation.** Durable event table; responses
  gain `_loop` + `_novelty` fields; ranking untouched; opt-in dampen env.
- **B. Re-rank from association counters.** No new table; dampen
  already-co-activated hits using Phase 4 counters. Cheapest, but only
  sees result overlap (no query-similarity side of a loop) and makes
  ranking an implicit function of history. Rejected.
- **C. A + loop-break behavior.** A's log and annotations, plus: on loop,
  a `novel` section (best unseen items beyond the normal top-N) and a
  pivot hint. Chosen — Tricia picked C (2026-12-30).

## Design

### 1. Schema (append to `haderach/schema.sql`, idempotent)

```sql
CREATE TABLE IF NOT EXISTS recall_events (
    id SERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    hermes_session_id TEXT NOT NULL,
    query TEXT NOT NULL,
    query_norm TEXT NOT NULL,
    embedding_json JSONB,                 -- NULL when no embedder available
    memory_ids INTEGER[] NOT NULL DEFAULT '{}',
    loop_kind TEXT NOT NULL DEFAULT 'none',  -- none | session | cross_session
    loop_reasons TEXT[] NOT NULL DEFAULT '{}',
    novelty_new INTEGER NOT NULL DEFAULT 0,
    novelty_seen INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_recall_events_session_ts
    ON recall_events (hermes_session_id, ts DESC);
```

Stored per event: the raw and normalized query, the query embedding when
available (for paraphrase-robust similarity), the returned memory ids, and
the verdicts — so the log is self-explaining and the detection logic stays
re-derivable.

### 2. New module `haderach/loop.py`

Pure core (unit-testable without a DB, fake cursor where SQL helpers are
needed — same pattern as `affect.py`):

- `enabled()` — master switch, default **on** (verdicts are informational;
  the `novel` section only appears when a loop actually fires).
- `normalize_query(q)` — casefold, collapse whitespace, strip.
- `query_similarity(norm_a, norm_b, vec_a, vec_b)` — 1.0 when normalized
  queries are equal; else cosine of the two vectors when both present;
  else 0.0 (honest: no basis to compare).
- `jaccard(sets_a, sets_b)` — 0.0 when either set is empty.
- `classify(recent_same_session, recent_other_sessions, cur_norm,
  cur_vec, cur_ids)` — applies the fire rule (any event with
  `query_similarity >= LOOP_QUERY_SIM` AND `jaccard(cur_ids, event_ids)
  >= LOOP_OVERLAP`) **separately to each pool**. Returns
  `(kind, reasons[])` with kind in `none | session | cross_session`.
  Both pools firing → kind is `session` (the stuck signal dominates)
  and the cross-session evidence is still recorded in `reasons` (and
  counted in stats). Each reason names pool, event id, and the two
  measured values (e.g. `"session event#12 qsim=0.92 overlap=0.75"`).
- `novelty_stats(cur_ids, recent_union)` — `(new, seen)` counts.
- `pick_novel(candidate_pool, recent_union, limit)` — top-ranked pool
  items not in the seen union, capped.
- `dampen_ranked(memories, seen_counts)` — re-score by
  `_rrf_score / (1 + count)` and re-sort (only used when the dampen env
  is on; count = number of recent events that surfaced that id).
- SQL helpers (cursor-in, provider calls): `record_event(...)`,
  `recent_events(cur, session_id, window, max_age_hours,
  other_sessions=False)` — default fetches the current session's
  events; `other_sessions=True` fetches events from *other*
  sessions (`hermes_session_id <> %s`, the cross-session pool).
  `max_age_hours > 0` adds `ts > now() - make_interval(hours => n)`;
  then `ORDER BY ts DESC LIMIT window`.

### 3. Configuration (module constants + env overrides, `HADERACH_*` convention)

| Env | Default | Meaning |
|---|---|---|
| `HADERACH_LOOP` | `true` | master switch (annotations + loop-break + log) |
| `HADERACH_LOOP_SCOPE` | `session` | `session` = only same-`hermes_session_id` events; `global` = Honcho-style, all sessions of the agent (cross-session loop/novelty) |
| `HADERACH_LOOP_MAX_AGE_HOURS` | `24` | time bound on the "recent" window (both scopes); `0` = unbounded. Keeps cross-session comparisons from spanning stale history |
| `HADERACH_LOOP_QUERY_SIM` | `0.85` | min query similarity for a loop |
| `HADERACH_LOOP_OVERLAP` | `0.50` | min Jaccard overlap of result sets |
| `HADERACH_LOOP_WINDOW` | `8` | max recent events considered (after the age filter) |
| `HADERACH_NOVEL_LIMIT` | `5` | max items in the `novel` section |
| `HADERACH_LOOP_DAMPEN` | `false` | opt-in soft re-rank of seen hits |

The full behavior is user-configurable via these env vars (no code
changes), in the same posture as Phase 4's τ/β and the existing
`HADERACH_ASSOC` / `HADERACH_AFFECT` switches. `haderach state`
reports the effective loop-layer config (enabled, scope, thresholds,
window, age bound) so the active behavior is inspectable, not assumed.

Defaults are starting points, not shipped guesses: loop firing on a real
re-ask is the acceptance test, thresholds are env-tunable (same posture
as Phase 4's τ/β).

### 4. Provider wiring (`provider._tool_recall`)

Inside the existing `with self._db.connection() as conn:` block, after the
Phase 4/5 blocks and only when `query` is non-empty and `loop.enabled()`:

1. `recent = L.recent_events(cur, scope, hermes_session_id, window,
   max_age)` — scope/age from the env config.
2. `loop, reasons = L.detect_loop(recent, norm, qvec, cur_ids)` and
   `new, seen = L.novelty_stats(cur_ids, union_of_recent_ids)`.
3. **Only when the loop fires**: fetch a wider pool —
   `R.recall_memories(conn, query, same backend args, limit=limit*4)` —
   and `novel = L.pick_novel(pool, recent_union, NOVEL_LIMIT)`. (One extra
   `embed_one` of the same query; acceptable.)
4. If `HADERACH_LOOP_DAMPEN` is on: `memories = L.dampen_ranked(...)`.
5. `L.record_event(...)` — append, commit.
6. Response rendering (text, matching existing sections):
   - always: one line under the memories section when `seen > 0`:
     `({seen} of these already surfaced recently)`.
   - on loop: `--- LOOP DETECTED ---` section with the reasons, a pivot
     hint (`try haderach_associate from a returned memory, or rephrase;
     unseen items below`), then a `--- NOVEL (not seen recently) ---`
     section listing the novel items (topic + content snippet).

Co-activation recording (Phase 4) and affective warp (Phase 5) run on the
final `memories` list as today; dampening (opt-in) is applied after them
and before rendering. The event log is written once, after all of it.

### 5. Tests

`tests/test_loop.py` (pure, no DB — consistent with the existing 100):
- normalize_query variants (case, whitespace, empty).
- query_similarity: equal norms → 1.0; both vectors → cosine; one vector
  missing → 0.0.
- jaccard edge cases incl. empty sets.
- detect_loop: fires on similar query + high overlap; not on different
  query; not on low overlap; boundary values at the thresholds; reasons
  name the offending event.
- recent_events: scope `session` vs `global` (assert the WHERE clause),
  age-bound applied / `0` = unbounded, window cap after filtering.
- novelty_stats new/seen counts; pick_novel dedupe vs. seen union + cap.
- dampen_ranked ordering + determinism (ties by id).
- `HADERACH_LOOP=false` → `enabled()` false.

`scripts/live_integration.py` extension (real Postgres):
- same query twice → second response contains `LOOP DETECTED` and a
  `NOVEL` section whose ids exclude the first response's ids;
- a genuinely different query → no `LOOP DETECTED`;
- `recall_events` table shows 3+ rows with coherent loop/new/seen fields
  (read back and assert).

### 6. Docs

- README roadmap: check off loop/novelty detection.
- ARCHITECTURE.md: new section (event log, detection rule, loop-break).
- `hermes-haderach` skill: update after verification (new env table,
  test count, "done through loop/novelty" status line).

## Verification Step (standing requirement)

1. `pytest -q` full suite green — actual output reported (100 + new).
2. `scripts/live_integration.py` exit 0, with the loop section of the
   second recall call captured in the transcript.
3. `haderach state` JSON shows the `recall_events` count.

## Builder's calls (settled, not agreed)

- Default `HADERACH_LOOP_SCOPE` is `session` (conservative — avoids
  false-positive loops spanning unrelated past sessions); `global`
  (Honcho-style cross-session) is a one-line env flip. Tricia can veto
  the default at approval.
- Default `HADERACH_LOOP_MAX_AGE_HOURS=24` keeps "recent" bounded even
  in global scope; `0` disables the time bound for full-history mode.
- Event table stores the query embedding when available (paraphrase
  robustness) — chosen over text-only comparison.
- Empty result sets: recorded with `memory_ids='{}'`, novelty 0/0,
  Jaccard 0 — they neither cause nor break a loop.
- v1 keeps events unpruned (fidelity over tidiness; follow-up noted).
- Loop-break pool fetch reuses `R.recall_memories` with `limit*4` — no
  new ranking code path.
- Damping applied after Phase 4/5, before rendering; co-activation pairs
  are order-insensitive so recording is unaffected.
