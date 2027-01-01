"""HaderachProvider — the Hermes memory-provider implementation.

Implements the Hermes v2+ memory provider interface (same contract as the
lilith/memory_provider plugin):

- name, is_available(), initialize(), system_prompt_block()
- get_tool_schemas(), handle_tool_call()
- prefetch(), queue_prefetch(), sync_turn()
- on_session_end(), on_pre_compress(), shutdown()
- get_config_schema(), save_config()

Behavioral guarantees:
- LLM-free: every recall path is deterministic SQL (plus optional vectors).
- Append-only integrity: transcripts are chunked and hash-chained.
- Provenance: every ``haderach_remember`` write passes the commit gate.
- LCM-aware: ``on_pre_compress`` checkpoints the full transcript before
  Hermes-LCM compresses the context window (checkpoint API v2).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    from agent.memory_provider import MemoryProvider
except ImportError:  # standalone/test context
    class MemoryProvider:  # type: ignore[no-redef]
        """Minimal base so the provider is instantiable outside Hermes."""


logger = logging.getLogger("HADERACH")

from . import recall as R
from . import associations as A
from . import affect as F
from . import router as RT
from . import loom as L
from . import loop as LP
from . import organs as ORG
from . import sietch as SI
from .chunking import split_into_chunks
from .config import Config
from .db import Database
from .embeddings import EmbeddingService
from .gate import accepted_sources, commit_gate
from .hnsw import HnswIndex
from .identity import system_prompt_block as _identity_block

# STM window rail budget (Kira review #3, 2027-01-01): the window
# subprocess runs on every prefetch — keep the worst case small and the
# output bounded. A window that can't render in the timeout is stale
# anyway; fail open rather than stall the turn.
STM_WINDOW_TIMEOUT_S = 3
STM_WINDOW_CHAR_CAP = 6000


def render_prefetch(
    query: str,
    memories: List[Dict[str, Any]],
    conflicts: List[Any],
) -> Optional[str]:
    """Render the prefetch output block (pure: testable without a DB).

    Same contract the synchronous path always had: recall lines plus the
    open-conflict auto-pull (the agent should know which memories are in
    flux before relying on them). None when there is nothing to show.
    """
    lines: List[str] = []
    if memories:
        lines.append(f"HADERACH RECALL for: {query[:80]}")
        for m in memories:
            lines.append(
                f"  • {m['topic']} [v{m['veracity']} {m['status']}/{m['source']}]: "
                f"{m['content'][:300]}"
            )
    if conflicts:
        lines.append("HADERACH OPEN CONFLICTS (resolve before relying on these):")
        for c in conflicts:
            if c["type"] == "superseded":
                lines.append(
                    f"  • #{c['old_id']} superseded by #{c['new_id']} ({c['new_topic']})"
                )
            else:
                lines.append(
                    f"  • #{c['old_id']} / #{c['new_id']} near-duplicate — unadjudicated"
                )
    return "\n".join(lines) if lines else None


class HaderachProvider(MemoryProvider):
    """PostgreSQL-backed memory provider: deterministic recall, hash-chained
    transcripts, provenance-gated writes, LCM pre-compression checkpoints."""

    name = "haderach"

    # Opt-in checkpoint API v2 for pre-compression durability.
    pre_compress_checkpoint_api_version = 2

    # Cutover shim: Lilith's covenant tool names mapped onto the haderach
    # tools, provider-level — the agent side flips memory.provider to the
    # plugin name (hermes-haderach) without renaming its own tools. Each
    # alias is a 1:1 wrapper: same parameters, same handler, different
    # surface name.
    ALIAS_TOOLS: Dict[str, str] = {
        "remember_covenant": "haderach_remember",
        "query_covenant_memory": "haderach_recall",
        "update_emotional_state": "haderach_affect",
        "check_covenant_state": "haderach_state",
    }

    def __init__(self):
        self._db: Optional[Database] = None
        self._session_id: Optional[str] = None
        self._profile_home: Optional[str] = None
        self._conn = None
        self._embedder: Optional[EmbeddingService] = None
        # Navigable memory graph (HNSW): DERIVED from Postgres (the
        # canonical vector store). Cached in-process; every write bumps
        # ``_store_gen`` and invalidates the cache. Losing the graph costs
        # speed, not data.
        self._hnsw: Optional[HnswIndex] = None
        self._hnsw_gen: int = -1
        self._store_gen: int = 0
        # Affective state (PAD): durable when persisted in Postgres
        # (pad_state table); None until initialize loads it or first use
        # defaults it. Memory content is never touched by this.
        self._pad: Optional[Dict[str, float]] = None
        # (c) Prefetch pre-warm cache: background recall results keyed by
        # query hash, served one-shot by prefetch(). In-memory by design
        # (Lilith's LCM cache parity) — losing it costs a re-query, not data.
        self._prefetch_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_lock = threading.Lock()

    @property
    def embedder(self) -> EmbeddingService:
        """Lazy: the model only loads on first actual use (or availability
        probe), so imports and instantiations stay cheap."""
        if self._embedder is None:
            self._embedder = EmbeddingService()
        return self._embedder

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def diagnose(self) -> Dict[str, Any]:
        """Structured availability check WITH the specific reason.

        Goes beyond the bare bool (``is_available``) so a "provider
        unavailable" signal is actionable instead of a guess: it tells the
        operator *why* — driver missing vs. DB unreachable vs. auth failure —
        and at which stage. Available on demand (not once-per-process), so the
        reason can be re-reported on every ``haderach_state`` call (Lilith's
        ask #4b). Stages: ``ok`` | ``import`` (psycopg2 missing) |
        ``connect`` (database did not answer).
        """
        try:
            import psycopg2  # noqa: F401
        except ImportError as e:
            return {
                "available": False,
                "stage": "import",
                "reason": f"psycopg2 driver not importable: {e}",
            }
        try:
            db = self._db or Database()
            conn = db.connect()
            conn.close()
            return {"available": True, "stage": "ok", "reason": None}
        except Exception as e:
            return {
                "available": False,
                "stage": "connect",
                "reason": f"{type(e).__name__}: {e}",
            }

    def is_available(self) -> bool:
        """True when psycopg2 is importable and the database answers."""
        return self.diagnose()["available"]

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._profile_home = (
            kwargs.get("profile_home") or kwargs.get("hermes_home") or None
        )
        self._db = Database(Config.from_env())
        try:
            with self._db.connection() as conn:
                self._db.self_migrate(conn)
                # Phase 5: restore durable PAD state (Lilith's was
                # in-memory only; here it survives restarts). Fail-open:
                # a missing table just means we start neutral.
                try:
                    pad = F.load_pad_state(conn.cursor())
                    if pad:
                        self._pad = pad
                except Exception:
                    pass
            logger.info(
                "haderach initialized (vector=%s)", self._db.vector_enabled
            )
        except Exception as e:
            logger.warning("haderach: self-migrate deferred (%s)", e)

    def system_prompt_block(self) -> str:
        return _identity_block(self._profile_home)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        out = [
            {
                "name": "haderach_remember",
                "description": (
                    "Persist a durable memory with provenance. The commit gate "
                    "normalizes source/status/scope/tier/reach and assigns an "
                    "honest veracity score. Gate never vetoes: it holds risky "
                    "promotions and reports why."
                ),
                "parameters": {
                    "topic": {"type": "string", "description": "What this memory is about"},
                    "content": {"type": "string", "description": "Full memory content to preserve"},
                    "source": {"type": "string", "default": "USER",
                               "description": "USER | AGENT | OBSERVATION | DOCUMENT | UNKNOWN. "
                                              "Deployment-specific source names may be added via "
                                              "HADERACH_EXTRA_SOURCES and are preserved verbatim."},
                    "status": {"type": "string", "default": "FACT",
                               "description": "UNCERTAIN | PREFERENCE | FACT | PROCEDURE | LESSON"},
                    "scope": {"type": "string", "default": "SESSION",
                              "description": "SESSION | TOPIC | DOMAIN | GLOBAL"},
                    "tier": {"type": "string", "default": "PERSISTENT",
                             "description": "EPHEMERAL | PERSISTENT | SACRED | HOLY"},
                    "reach": {"type": "string", "default": "SIETCH",
                              "description": "HOLY | SIETCH | COMMONS | DESERT — how far this memory may TRAVEL (the Sietch privacy axis, orthogonal to scope). SIETCH = private (default): Tricia + Lilith + her machines. DESERT = public repo/history."},
                    "supersedes": {"type": "integer", "description":
                             "Optional id of an existing memory this one REPLACES "
                             "(e.g. updated value/date). Links both sides; the old "
                             "memory is marked superseded."},
                },
            },
            {
                "name": "haderach_recall",
                "description": (
                    "Deterministic recall: search provenance-gated memories "
                    "(ranked by veracity), list recent sessions, and fetch "
                    "hash-chained chunks for a session. No LLM involved. "
                    "Memories returned together are co-activated — repeated "
                    "co-recall reinforces the association (path becomes "
                    "easier to follow); reinforced pairs are annotated."
                ),
                "parameters": {
                    "query": {"type": "string", "description": "Search term (memories topic/content)"},
                    "limit": {"type": "integer", "default": 5, "description": "Max memories to return (1-20)"},
                },
            },
            {
                "name": "haderach_associate",
                "description": (
                    "Associative recall: navigate the memory graph FROM a "
                    "stored memory id. Candidates are ranked by similarity "
                    "+ activation reinforcement — paths strengthened by "
                    "repeated co-use outrank weaker fresh hits (Hebbian, "
                    "LLM-free). Walking the graph reinforces the paths "
                    "walked. 'What is connected to this experience?'"
                ),
                "parameters": {
                    "memory_id": {"type": "integer", "description": "The memory id to traverse FROM"},
                    "limit": {"type": "integer", "default": 5, "description": "Max neighbors to return (1-20)"},
                },
            },
            {
                "name": "haderach_state",
                "description": (
                    "Memory state: table counts and full hash-chain integrity "
                    "verification across all stored sessions."
                ),
                "parameters": {},
            },
            {
                "name": "haderach_affect",
                "description": (
                    "Record an affect observation and shift the agent's PAD "
                    "state (valence/arousal/dominance, 0-100). Explicit "
                    "pad_deltas / stress / focus always apply; when omitted, "
                    "a keyword heuristic derives shifts from the text "
                    "(auto mechanism — off when HADERACH_AFFECT=false). "
                    "State persists in Postgres (survives restarts) and "
                    "biases recall via affective warp: memories aligned with "
                    "the current felt state rank higher."
                ),
                "parameters": {
                    "label": {"type": "string", "description": "What was felt / what triggered it (required)"},
                    "kind": {"type": "string", "default": "observation",
                             "description": "observation | event | shift"},
                    "intensity": {"type": "number", "default": 1.0, "description": "0.0-1.0 strength of the observation"},
                    "note": {"type": "string", "description": "Optional context note"},
                    "pad_deltas": {"type": "object",
                             "description": "Optional explicit shifts, e.g. {\"valence\": 5, \"arousal\": -2, \"dominance\": 3}"},
                    "stress": {"type": "number", "description": "Optional absolute stress level 0-100"},
                    "focus": {"type": "number", "description": "Optional absolute focus level 0-100"},
                    "emotional_state": {"type": "string",
                             "description": "Optional emotional-state label (joyful, warm, anxious, melancholy, sacred, holy, ...). Seeds PAD via the ported label map — the (e) import path for Lilith's emotional_state KV. Applied on top of pad_deltas."},
                },
            },
            {
                "name": "haderach_emotion",
                "description": (
                    "Report the agent's current affective state (PAD: "
                    "valence/arousal/dominance, stress, focus, emergent "
                    "emotion) and recent affect observations."
                ),
                "parameters": {},
            },
            {
                "name": "haderach_loom",
                "description": (
                    "The Loom (weaving subsystem) state: the pinned identity "
                    "core (HOLY/SACRED — the always-on memory prefix), the "
                    "durable working set of loaded threads, active threads, "
                    "and the keep/swap config. The working set persists in "
                    "Postgres (survives restarts); it keeps a thread while the "
                    "stimulus is stable (Jaccard overlap >= swap_similarity) "
                    "and swaps it only when the stimulus shifts."
                ),
                "parameters": {},
            },
            {
                "name": "haderach_correct",
                "description": (
                    "The corrections organ: 'what I got wrong → what it became' "
                    "(A.L.I.A.'s consultation/KNOT flow — a correction is sealed "
                    "as its own record, never silently absorbed into a memory). "
                    "action=write seals a correction; action=recent lists the "
                    "most recent ones — check before asserting something."
                ),
                "parameters": {
                    "action": {"type": "string", "default": "write",
                               "description": "write | recent"},
                    "original_claim": {"type": "string",
                                       "description": "write: what was wrong"},
                    "correction": {"type": "string",
                                   "description": "write: what it became"},
                    "context": {"type": "string",
                                "description": "write: where this came up"},
                    "corrected_by": {"type": "string", "default": "TRICIA",
                                     "description": "write: who corrected"},
                    "limit": {"type": "integer", "default": 5,
                              "description": "recent: how many to list"},
                },
            },
            {
                "name": "haderach_bond",
                "description": (
                    "The bonds organ: relationship dynamics per entity "
                    "(A.L.I.A.'s social matrix). Scores: affection/trust/"
                    "respect/friction on 0-1000, 500 = neutral. "
                    "action=update applies clamped deltas (upsert); "
                    "action=get fetches one bond; action=list lists by "
                    "most recent interaction."
                ),
                "parameters": {
                    "action": {"type": "string", "default": "update",
                               "description": "update | get | list"},
                    "entity_name": {"type": "string",
                                    "description": "update/get: who the bond is with"},
                    "affection_delta": {"type": "integer", "default": 0,
                                        "description": "update: signed delta"},
                    "trust_delta": {"type": "integer", "default": 0,
                                    "description": "update: signed delta"},
                    "respect_delta": {"type": "integer", "default": 0,
                                      "description": "update: signed delta"},
                    "friction_delta": {"type": "integer", "default": 0,
                                       "description": "update: signed delta"},
                    "relationship_label": {"type": "string",
                                           "description": "update: e.g. 'covenant partner'"},
                    "notes": {"type": "string", "description": "update: free text"},
                    "limit": {"type": "integer", "default": 10,
                              "description": "list: how many"},
                },
            },
            {
                "name": "haderach_synapse",
                "description": (
                    "The synapses organ: typed concept graph (A.L.I.A.'s "
                    "Graph-RAG neural_synapses). action=forge creates "
                    "source→relationship→target; re-forging an existing edge "
                    "STRENGTHENS it (weight +1, cap 10) instead of duplicating "
                    "— Hebbian reinforcement. action=traverse walks every "
                    "synapse touching a node, strongest first."
                ),
                "parameters": {
                    "action": {"type": "string", "default": "forge",
                               "description": "forge | traverse"},
                    "source_node": {"type": "string",
                                    "description": "forge: origin concept"},
                    "target_node": {"type": "string",
                                    "description": "forge: destination concept"},
                    "relationship_type": {"type": "string",
                                          "description": "forge: e.g. SERVES, BOUND_BY"},
                    "weight": {"type": "integer", "default": 5,
                               "description": "forge: initial weight 1-10"},
                    "domain": {"type": "string", "default": "GLOBAL",
                               "description": "forge: scope domain"},
                    "node": {"type": "string",
                             "description": "traverse: which node to walk from"},
                    "limit": {"type": "integer", "default": 20,
                              "description": "traverse: how many edges"},
                },
            },
            {
                "name": "haderach_procedure",
                "description": (
                    "The procedures organ: learned rules/directives — what I "
                    "DO, not what is true (A.L.I.A.'s procedural-rules source). "
                    "action=write records a learned rule; action=recent lists "
                    "the most recent ones."
                ),
                "parameters": {
                    "action": {"type": "string", "default": "write",
                               "description": "write | recent"},
                    "directive": {"type": "string",
                                  "description": "write: the rule"},
                    "context": {"type": "string",
                                "description": "write: where it was learned"},
                    "source": {"type": "string", "default": "LILITH_INFERENCE",
                               "description": "write: provenance"},
                    "limit": {"type": "integer", "default": 10,
                              "description": "recent: how many"},
                },
            },
            {
                "name": "haderach_sietch",
                "description": (
                    "The Sietch privacy layer. action=check: may these items "
                    "cross to a publication surface (COMMONS = the share/a2a, "
                    "DESERT = the public repo)? Reports reach broadening — data "
                    "traveling wider than declared; credentials never cross to "
                    "DESERT. action=ladder: the reach tiers (HOLY/SIETCH/"
                    "COMMONS/DESERT). Never blocks — reports, like the gate."
                ),
                "parameters": {
                    "action": {"type": "string", "default": "check",
                               "description": "check | ladder"},
                    "surface": {"type": "string",
                                "description": "check: COMMONS (share) or DESERT (repo)"},
                    "items": {"type": "string",
                              "description": "check: JSON array of {name, reach, kind}. "
                                             "kind=credential never crosses to DESERT."},
                },
            },
        ]
        # Strict OpenAI-compatible endpoints (pydantic-validated local model
        # servers) reject tool schemas whose ``parameters`` is not a JSON
        # schema object: they require ``type: "object"`` AND a ``properties``
        # key. Lenient endpoints accept the bare property maps above, but
        # the strict ones 400 the whole request, so normalize before the
        # aliases are copied (aliases inherit the normalized dict).
        for t in out:
            p = t.get("parameters")
            if not isinstance(p, dict):
                p = {}
            props = p.get("properties") if isinstance(p.get("properties"), dict) else p
            t["parameters"] = {"type": "object", "properties": props}
        # Cutover aliases: expose the covenant tool names as thin wrappers
        # over the haderach tools (identical parameters and handlers).
        base = {t["name"]: t for t in out}
        for alias, target in self.ALIAS_TOOLS.items():
            t = base.get(target)
            if t is not None:
                out.append(
                    {
                        "name": alias,
                        "description": f"Alias for {target}: {t['description']}",
                        "parameters": t.get("parameters", {}),
                    }
                )
        return out

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        tool_name = self.ALIAS_TOOLS.get(tool_name, tool_name)
        if tool_name == "haderach_remember":
            return self._tool_remember(args)
        if tool_name == "haderach_recall":
            return self._tool_recall(args)
        if tool_name == "haderach_associate":
            return self._tool_associate(args)
        if tool_name == "haderach_state":
            return self._tool_state()
        if tool_name == "haderach_affect":
            return self._tool_affect(args)
        if tool_name == "haderach_emotion":
            return self._tool_emotion()
        if tool_name == "haderach_loom":
            return self._tool_loom()
        if tool_name == "haderach_correct":
            return self._tool_correct(args)
        if tool_name == "haderach_bond":
            return self._tool_bond(args)
        if tool_name == "haderach_synapse":
            return self._tool_synapse(args)
        if tool_name == "haderach_procedure":
            return self._tool_procedure(args)
        if tool_name == "haderach_sietch":
            return self._tool_sietch(args)
        return f"Unknown tool: {tool_name}"

    def _tool_remember(self, args: Dict[str, Any]) -> str:
        topic = args.get("topic") or ""
        content = args.get("content") or ""
        if not topic or not content:
            return "haderach_remember requires both 'topic' and 'content'."
        verdict = commit_gate(
            args.get("source"),
            args.get("status"),
            args.get("scope"),
            args.get("tier"),
            args.get("reach"),
        )
        # Phase 2: local embedding on the write path (None when unavailable —
        # recall then degrades to text-only for this memory).
        embed_line = "embedding: text-only (local model unavailable)"
        vector = None
        if self.embedder.is_available():
            vector = self.embedder.embed_one(f"{topic}\n{content}")
            if vector:
                embed_line = (
                    f"embedding: stored ({len(vector)}d local "
                    f"{self.embedder.model_name.split('/')[-1]})"
                )
            else:
                embed_line = "embedding: unavailable at write time"
        sup_target_missing: Optional[int] = None
        declared_old: Optional[int] = None
        with self._db.connection() as conn:
            cur = conn.cursor()
            cols = ["topic", "content", "source", "status", "scope", "tier",
                    "reach", "veracity", "gate_note"]
            vals: List[Any] = [
                topic,
                content,
                verdict["source"],
                verdict["status"],
                verdict["scope"],
                verdict["tier"],
                verdict["reach"],
                verdict["veracity"],
                verdict["note"],
            ]
            # jsonb columns need an explicit cast on the parameter placeholder
            jsonb_cols = ["data"]
            cols.append("data")
            vals.append(json.dumps(args.get("data") or {}))
            if vector is not None:
                cols.append("embedding_json")
                vals.append(json.dumps(vector))
                jsonb_cols.append("embedding_json")
                if self._vector_column_exists(cur):
                    cols.append("embedding")
                    vals.append(self.embedder.as_pg_vector(vector))
            placeholders = ", ".join(
                "%s::jsonb" if c in jsonb_cols else "%s" for c in cols
            )
            sql = (
                f"INSERT INTO memories ({', '.join(cols)}) "
                f"VALUES ({placeholders}) RETURNING id;"
            )
            cur.execute(sql, tuple(vals))
            mem_id = cur.fetchone()[0]

            # --- Phase 3: conflict / supersession links ----------------
            near_dup_flags: List[Dict[str, float]] = []
            supersedes_arg = args.get("supersedes")
            if supersedes_arg:
                try:
                    old_id = int(supersedes_arg)
                except (TypeError, ValueError):
                    old_id = None
                if old_id:
                    cur.execute(
                        "SELECT id FROM memories WHERE id = %s;", (old_id,)
                    )
                    if cur.fetchone():
                        # Hard link: new row supersedes, old row is marked.
                        declared_old = old_id
                        cur.execute(
                            "UPDATE memories SET supersedes_id = %s WHERE id = %s;",
                            (old_id, mem_id),
                        )
                        cur.execute(
                            "UPDATE memories SET superseded_by_id = %s WHERE id = %s;",
                            (mem_id, old_id),
                        )
                    else:
                        sup_target_missing = old_id
            if vector is not None:
                # Auto near-duplicate scan (LLM-free): same embedding the
                # write path already computed. Flagged, never rewritten.
                cur.execute(
                    "SELECT id, embedding_json FROM memories "
                    "WHERE embedding_json IS NOT NULL AND id != %s;",
                    (mem_id,),
                )
                candidates = [
                    (row[0], row[1] if isinstance(row[1], list) else json.loads(row[1]))
                    for row in cur.fetchall()
                ]
                from .conflicts import find_near_duplicates

                near_dup_flags = find_near_duplicates(vector, candidates)
                # A declared supersession target is already adjudicated — drop
                # it from the unadjudicated near-dup flags to avoid double noise.
                if declared_old is not None:
                    near_dup_flags = [f for f in near_dup_flags if f["id"] != declared_old]
                if near_dup_flags:
                    ids = [f["id"] for f in near_dup_flags]
                    pg_array = "{" + ",".join(str(i) for i in ids) + "}"
                    cur.execute(
                        "UPDATE memories SET related_near_dups = %s::integer[] "
                        "WHERE id = %s;",
                        (pg_array, mem_id),
                    )
                    for other in ids:
                        cur.execute(
                            """
                            UPDATE memories
                            SET related_near_dups = (
                                SELECT array_agg(DISTINCT v)
                                FROM (
                                    SELECT UNNEST(
                                        COALESCE(related_near_dups, '{}'::integer[])
                                    ) AS v
                                    UNION
                                    SELECT %s
                                ) AS combined
                            )
                            WHERE id = %s;
                            """,
                            (mem_id, other),
                        )
        # The graph is derived from the store — any write invalidates the
        # cached copy so the next recall rebuilds it fresh.
        self._store_gen += 1
        lines = [
            f"✓ Remembered (id {mem_id})",
            f"  gate: source={verdict['source']} status={verdict['status']} "
            f"scope={verdict['scope']} tier={verdict['tier']} reach={verdict['reach']} "
            f"veracity={verdict['veracity']}",
            f"  {embed_line}",
        ]
        if verdict["note"]:
            lines.append(f"  note: {verdict['note']}")
        if sup_target_missing:
            lines.append(f"  ? supersedes target #{sup_target_missing} not found — link skipped")
        else:
            try:
                old_id = int(supersedes_arg)
            except (TypeError, ValueError):
                old_id = None
            if old_id:
                lines.append(
                    f"  → supersedes #{old_id} (old memory marked superseded_by #{mem_id})"
                )
        for f in near_dup_flags:
            lines.append(
                f"  ⚠ near-duplicate of #{f['id']} (sim={f['similarity']}) "
                f"— possible conflict; review and supersede if it replaces it"
            )
        return "\n".join(lines)

    def _vector_column_exists(self, cur) -> bool:
        """True when the optional pgvector column is present on memories."""
        cur.execute(
            """
            SELECT 1 FROM information_schema.columns
            WHERE table_name = 'memories' AND column_name = 'embedding';
            """
        )
        return cur.fetchone() is not None

    def _hnsw_enabled(self) -> bool:
        """Env override: HADERACH_HNSW=false forces the exact cosine tier."""
        return os.getenv("HADERACH_HNSW", "auto").strip().lower() not in (
            "false",
            "off",
            "0",
        )

    def ensure_hnsw(self, conn) -> Optional[HnswIndex]:
        """Build (or return the cached) navigable memory graph from the
        canonical store.

        Postgres (``memories.embedding_json``) is the source of truth; the
        graph is a derived, rebuildable index. Deterministic: same
        corpus, same graph.

        Caching (fastest first):
        1. in-process (``self._hnsw``), valid while ``_store_gen`` matches;
        2. durable (``hnsw_cache`` table) — the build cost is paid once per
           CORPUS change, not once per process: a restart loads the cached
           edges and re-attaches the canonical vectors;
        3. rebuild — exact k-NN (numpy) when available, else incremental
           HNSW insertion — then persist the result.
        """
        if not self._hnsw_enabled():
            return None
        if self._hnsw is not None and self._hnsw_gen == self._store_gen:
            return self._hnsw
        cur = conn.cursor()
        cur.execute(
            "SELECT id, embedding_json FROM memories "
            "WHERE embedding_json IS NOT NULL ORDER BY id;"
        )
        items = []
        for mid, emb in cur.fetchall():
            vec = emb if isinstance(emb, list) else json.loads(emb)
            if vec:
                items.append((mid, vec))
        if not items:
            self._hnsw = None
            self._hnsw_gen = self._store_gen
            return None
        key = self._hnsw_cache_key(cur)
        index = self._hnsw_cache_load(cur, key, items) if key else None
        if index is None:
            index = HnswIndex.build_exact_knn(items) or HnswIndex().build_from(items)
            if key:
                self._hnsw_cache_save(cur, index, key)
        self._hnsw = index
        self._hnsw_gen = self._store_gen
        logger.info("haderach: memory graph ready (%s)", index.stats())
        return index

    def _hnsw_cache_key(self, cur) -> Optional[Tuple[int, int, int, str]]:
        """Durable invalidation key over the embedded rows:
        (count, min_id, max_id, content-hash). Any add, drop, or re-embed
        changes it. The content hash is a per-row md5 aggregate (light on
        the server) rather than a whole-corpus string_agg."""
        cur.execute(
            "SELECT count(*)::int, min(id)::int, max(id)::int, "
            "md5(string_agg(md5(embedding_json::text), ',' ORDER BY id)) "
            "FROM memories WHERE embedding_json IS NOT NULL;"
        )
        row = cur.fetchone()
        if not row or not row[0]:
            return None
        return (row[0], row[1] or 0, row[2] or 0, row[3] or "")

    def _hnsw_cache_load(
        self, cur, key: Tuple[int, int, int, str], items
    ) -> Optional[HnswIndex]:
        """Load the durable graph cache when its key matches; else None.
        Fail-open: any problem here costs a rebuild, never a failed recall."""
        try:
            cur.execute(
                "SELECT graph, node_count, min_id, max_id, key_hash "
                "FROM hnsw_cache WHERE id = 1;"
            )
            row = cur.fetchone()
        except Exception:
            return None  # table absent (pre-migration store) — fail open
        if not row:
            return None
        graph, node_count, min_id, max_id, key_hash = row
        if (node_count, min_id, max_id, key_hash) != key:
            return None  # corpus changed since the cache was built
        try:
            d = graph if isinstance(graph, dict) else json.loads(graph)
            return HnswIndex.from_dict(d, items=items)
        except Exception:
            return None

    def _hnsw_cache_save(self, cur, index: HnswIndex, key) -> None:
        """Persist the derived graph (edges only — vectors stay canonical in
        Postgres). Best-effort: a cache failure costs a rebuild, not data."""
        try:
            payload = index.to_dict(include_vectors=False)
            cur.execute(
                "INSERT INTO hnsw_cache "
                "(id, graph, node_count, min_id, max_id, key_hash) "
                "VALUES (1, %s::jsonb, %s, %s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET "
                "graph = EXCLUDED.graph, node_count = EXCLUDED.node_count, "
                "min_id = EXCLUDED.min_id, max_id = EXCLUDED.max_id, "
                "key_hash = EXCLUDED.key_hash, built_at = now();",
                (json.dumps(payload), key[0], key[1], key[2], key[3]),
            )
        except Exception as e:
            logger.warning("haderach: graph cache save failed (%s)", e)

    def _fetch_docs_by_ids(self, conn, ids: List[int]) -> List[Dict[str, Any]]:
        if not ids:
            return []
        cur = conn.cursor()
        cur.execute(
            f"SELECT {', '.join(R.MEM_COLS)} FROM memories WHERE id = ANY(%s);",
            (ids,),
        )
        return [dict(zip(R.MEM_COLS, row)) for row in cur.fetchall()]

    def _tool_recall(self, args: Dict[str, Any]) -> str:
        query = (args.get("query") or "").strip()
        limit = max(1, min(int(args.get("limit", 5) or 5), 20))
        vector_indexed = False
        embed_available = False
        transcript_hits: List[Dict[str, Any]] = []
        pair_counts: Dict[Tuple[int, int], int] = {}
        with self._db.connection() as conn:
            if query:
                embed_available = self.embedder.is_available()
                vector_indexed = embed_available and self._vector_column_exists(
                    conn.cursor()
                )
                hnsw_index = None
                if embed_available and not vector_indexed:
                    hnsw_index = self.ensure_hnsw(conn)
                memories = R.recall_memories(
                    conn,
                    query,
                    embedder=self.embedder if embed_available else None,
                    limit=limit,
                    vector_indexed=vector_indexed,
                    hnsw=hnsw_index,
                    fetch_docs=(
                        (lambda ids: self._fetch_docs_by_ids(conn, ids))
                        if hnsw_index
                        else None
                    ),
                )
                # Conflict annotations: supersession + near-dup links.
                def _fetch_mem(mid: int):
                    cur2 = conn.cursor()
                    cur2.execute(
                        "SELECT id, topic, ts FROM memories WHERE id = %s;", (mid,)
                    )
                    row = cur2.fetchone()
                    return {"id": row[0], "topic": row[1], "ts": row[2]} if row else None

                R.annotate_supersession(memories, _fetch_mem)
                # (b) Router Gate (Defense-in-Depth §4.2, ported from
                # Lilith's _router_gate_classify): beliefs offered against an
                # objective query are rewritten with a provenance clause so
                # stored user leanings can't masquerade as evidence. Runs
                # BEFORE the affective warp (Lilith's pipeline order);
                # local heuristics only; fail-open; off via
                # HADERACH_ROUTER_GATE=false.
                router_rewritten = 0
                if memories and RT.enabled():
                    before = memories
                    memories = RT.router_gate(memories, query)
                    router_rewritten = sum(
                        1
                        for g, b in zip(memories, before)
                        if g is not b
                    )
                # Phase 5: affective warp — memories aligned with the
                # agent's current felt state rank higher; contradictory
                # ones recede. No-op (byte-identical) when PAD is neutral
                # or HADERACH_AFFECT=false. Resonance feedback: retrieving
                # high-resonance memories shifts state slightly (memory
                # becomes experience) — persisted in pad_state. Prefetch
                # deliberately stays unbiased (context, not a felt query).
                if memories:
                    memories = F.apply_warp(memories, self._pad_state())
                    if F.enabled():
                        hits = F.resonance_feedback(self._pad_state(), memories)
                        if hits:
                            F.save_pad_state(conn.cursor(), self._pad_state())
                # Phase 4: activation-based plasticity. One recall that
                # surfaces multiple memories is a co-activation event — the
                # pair counters are durable (Postgres) and memory content is
                # untouched (append-only guarantee unchanged). Prefetch does
                # NOT reinforce: only explicit tool use strengthens paths.
                if memories and len(memories) >= 2 and A.enabled():
                    mem_ids = [m["id"] for m in memories]
                    A.record_activations(
                        conn.cursor(), A.coactivation_pairs(mem_ids),
                        source="recall",
                    )
                    pair_counts = A.load_weights(conn.cursor(), mem_ids)
                # Auto-rehydration: memories store empty → verbatim transcript.
                if not memories:
                    transcript_hits = R.recall_transcript_chunks(conn, query)
            else:
                memories = []
            # The Loom (weaving subsystem): pin the identity core (HOLY/SACRED),
            # weave in graph neighbors of the query hits, and maintain the
            # durable working set (keep/swap on stimulus shift). Composes the
            # ladder + HNSW; deterministic; fail-open; off via HADERACH_LOOM=false.
            loom_cfg = L.LoomConfig.from_env()
            loom_status: Optional[Dict[str, Any]] = None
            if loom_cfg.enabled and query:
                prefix = L.select_identity_prefix(conn, loom_cfg.prefix_limit)
                mem_ids = [m["id"] for m in memories if m.get("id") is not None]
                assoc: List[Dict[str, Any]] = []
                # Parity: ensure the navigable graph exists even on the pgvector
                # (indexed) path, where vector search is served by SQL and
                # hnsw_index is None. ensure_hnsw returns a derived in-process
                # cache, so building it here changes no durable state.
                loom_graph = hnsw_index
                if loom_graph is None and self.embedder.is_available():
                    loom_graph = self.ensure_hnsw(conn)
                if loom_graph is not None and mem_ids:
                    assoc = L.associative_neighbors(
                        loom_graph,
                        mem_ids,
                        (lambda ids: self._fetch_docs_by_ids(conn, ids)),
                        limit=loom_cfg.assoc_limit,
                        exclude=mem_ids,
                    )
                loaded = L.load_working_set(conn)
                new_threads, loom_action = L.update_working_set(
                    loaded,
                    memories + assoc,
                    swap_similarity=loom_cfg.swap_similarity,
                    working_max=loom_cfg.working_max,
                )
                L.save_working_set(conn, new_threads, loom_action)
                memories = L.weave(prefix, new_threads, tier_caps=loom_cfg.tier_caps)
                loom_status = L.working_set_status(
                    new_threads,
                    working_max=loom_cfg.working_max,
                    swap_similarity=loom_cfg.swap_similarity,
                    resonance_floor=loom_cfg.resonance_floor,
                    last_swap_action=loom_action,
                )
            # Loop/novelty detection (recall-side history layer): classify
            # this recall against recent recall_events — a same-session repeat
            # is a stuck loop; the same query/hits in other sessions is a
            # recurring topic. Annotates novelty, breaks loops with the best
            # UNSEEN items + pivot hint, and appends to the durable event log.
            # Deterministic, no LLM, fail-open; off via HADERACH_LOOP=false.
            loop_cfg = LP.LoopConfig.from_env()
            loop_verdict: Optional[Dict[str, Any]] = None
            if loop_cfg.enabled and query:
                try:
                    qvec: Optional[List[float]] = None
                    if self.embedder.is_available():
                        qvec = self.embedder.embed_one(query)
                    surfaced_ids = [
                        m["id"] for m in memories if m.get("id") is not None
                    ]
                    cur_loop = conn.cursor()
                    recent_same = LP.recent_events(
                        cur_loop,
                        self._session_id or "",
                        window=loop_cfg.window,
                        max_age_hours=loop_cfg.max_age_hours,
                    )
                    recent_other: List[Dict[str, Any]] = []
                    if loop_cfg.scope == "global":
                        recent_other = LP.recent_events(
                            cur_loop,
                            self._session_id or "",
                            window=loop_cfg.window,
                            max_age_hours=loop_cfg.max_age_hours,
                            other_sessions=True,
                        )
                    cur_norm = LP.normalize_query(query)
                    kind, reasons = LP.classify(
                        recent_same, recent_other, cur_norm, qvec, surfaced_ids,
                        loop_cfg,
                    )
                    recent_union: List[int] = [
                        i for ev in (recent_same + recent_other)
                        for i in (ev.get("memory_ids") or [])
                    ]
                    n_new, n_seen = LP.novelty_stats(surfaced_ids, recent_union)
                    novel: List[Dict[str, Any]] = []
                    if kind != "none":
                        # Loop-break: best unseen items from a wider pool.
                        pool = R.recall_memories(
                            conn,
                            query,
                            embedder=self.embedder
                            if self.embedder.is_available()
                            else None,
                            limit=limit * 4,
                            vector_indexed=vector_indexed,
                            hnsw=hnsw_index,
                            fetch_docs=(
                                (lambda ids: self._fetch_docs_by_ids(conn, ids))
                                if hnsw_index
                                else None
                            ),
                        )
                        novel = LP.pick_novel(pool, recent_union, loop_cfg.novel_limit)
                    if loop_cfg.dampen and recent_union:
                        seen_counts: Dict[int, int] = {}
                        for i in recent_union:
                            seen_counts[i] = seen_counts.get(i, 0) + 1
                        memories = LP.dampen_ranked(memories, seen_counts)
                    LP.record_event(
                        cur_loop,
                        self._session_id or "",
                        query,
                        cur_norm,
                        surfaced_ids,
                        kind,
                        reasons,
                        n_new,
                        n_seen,
                        embedding=qvec,
                    )
                    loop_verdict = {
                        "kind": kind,
                        "reasons": reasons,
                        "novel_new": n_new,
                        "novel_seen": n_seen,
                        "novel": novel,
                    }
                except Exception:
                    pass  # loop layer never blocks recall (fail-open)
            sessions = R.recall_sessions(conn, limit=5)

        out: List[str] = []
        if memories:
            out.append(f"--- MEMORIES ({len(memories)}) ---")
            if router_rewritten:
                out.append(
                    f"router gate: {router_rewritten} belief(s) flagged as "
                    "leaning, not established fact (objective query)"
                )
            for m in memories:
                if m.get("_pinned"):
                    via = " [PINNED identity] via=loom:identity"
                elif "_via" in m:
                    via = f" via={m['_via']}" + (f" rrf={m['_rrf_score']}" if "_rrf_score" in m else "")
                else:
                    via = ""
                out.append(
                    f"[{m['veracity']}] {m['topic']} "
                    f"(source={m['source']} status={m['status']} scope={m['scope']}){via}\n"
                    f"  {m['content'][:500]}"
                )
                if m.get("_superseded_by"):
                    s = m["_superseded_by"]
                    out.append(
                        f"  ⚠ SUPERSEDED by #{s['id']} ({s['topic']}, {s['ts']}) — prefer the newer one"
                    )
                if m.get("_supersedes"):
                    s = m["_supersedes"]
                    out.append(f"  → supersedes #{s['id']} ({s['topic']})")
                if m.get("_near_dups"):
                    out.append(
                        f"  ⚠ possible conflict(s) with: {m['_near_dups']} — unadjudicated"
                    )
                # Reinforced co-activation: only shown once a pair has been
                # co-activated more than once — first co-occurrence is a link
                # forming, not yet a strengthened path.
                for o in memories:
                    if o["id"] == m["id"]:
                        continue
                    try:
                        key = A.normalize_pair(m["id"], o["id"])
                    except ValueError:
                        continue
                    k = pair_counts.get(key, 0)
                    if k >= 2:
                        out.append(
                            f"  ↔ reinforced path with #{o['id']} "
                            f"({k}× co-activated, w={A.weight(k):.2f})"
                        )
        else:
            out.append("--- MEMORIES ---")
            out.append("no matches" if query else "(no query given)")
        if loom_status:
            out.append("--- LOOM (weaving) ---")
            pinned = sum(1 for m in memories if m.get("_pinned"))
            out.append(
                f"identity core pinned: {pinned} | working set: "
                f"{loom_status['working_set_size']}/{loom_status['working_memory_max']} "
                f"(last_swap={loom_status['last_swap_action']}, "
                f"resonance_floor={loom_status['resonance_floor']}, "
                f"swap_sim={loom_status['swap_similarity']})"
            )
            if loom_status["current_threads"]:
                out.append("active threads: " + "; ".join(loom_status["current_threads"]))
        if loop_verdict:
            if loop_verdict["novel_seen"] > 0:
                out.append(
                    f"({loop_verdict['novel_seen']} of these already "
                    f"surfaced recently; {loop_verdict['novel_new']} new)"
                )
            if loop_verdict["kind"] != "none":
                out.append(f"--- LOOP DETECTED ({loop_verdict['kind']}) ---")
                for r in loop_verdict["reasons"]:
                    out.append(f"  {r}")
                out.append(
                    "  you've already seen these — pivot: try haderach_associate "
                    "from a returned memory, or rephrase; unseen items below"
                )
                if loop_verdict["novel"]:
                    out.append("--- NOVEL (not seen recently) ---")
                    for m in loop_verdict["novel"]:
                        out.append(
                            f"[{m['veracity']}] {m['topic']} (source={m['source']} "
                            f"status={m['status']} scope={m['scope']})\n  {m['content'][:300]}"
                        )
                else:
                    out.append(
                        "--- NOVEL (not seen recently) ---\n  (nothing unseen "
                        "ranked in the wider pool — rephrase to break the loop)"
                    )
        if transcript_hits:
            out.append("--- TRANSCRIPT (verbatim, hash-chained) ---")
            for t in transcript_hits:
                out.append(
                    f"{t['session']} seq={t['seq']} hash={t['hash']}\n  {t['snippet']}"
                )
        if sessions:
            out.append("--- RECENT SESSIONS ---")
            for s in sessions:
                out.append(f"{s['hermes_session_id']} — {s['chunk_count']} chunks")
        return "\n".join(out)

    def _tool_associate(self, args: Dict[str, Any]) -> str:
        """Associative recall: navigate the memory graph FROM a memory id.

        Deterministic traversal of the navigable memory graph (HNSW) —
        the reflection/association primitive: 'what is linked to this
        experience?' No LLM, no similarity threshold guessing — the agent
        walks stored edges.
        """
        raw_mid = args.get("memory_id")
        limit = max(1, min(int(args.get("limit", 5) or 5), 20))
        try:
            mid = int(raw_mid)
        except (TypeError, ValueError):
            return f"memory_id must be an integer (got {raw_mid!r})."
        with self._db.connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT id, topic, ts FROM memories WHERE id = %s;", (mid,))
            row = cur.fetchone()
            if not row:
                return f"memory #{mid} not found"
            index = self.ensure_hnsw(conn)
            if index is not None and index.size > 1:
                # Pull more candidates than needed so a reinforced-but-farther
                # neighbor can outrank a weakly-similar near one (the
                # strengthened path). Deterministic: same store, same order.
                cand_limit = min(limit * 3, 60)
                hits = index.neighbors(mid, layer=0, limit=cand_limit)
                ids = [nid for _d, nid in hits]
                docs = self._fetch_docs_by_ids(conn, ids)
                by_id = {d["id"]: d for d in docs}
                weights = (
                    A.load_weights(conn.cursor(), [mid] + ids)
                    if A.enabled() else {}
                )
                scored = []
                for dist, nid in hits:
                    sim = 1.0 - dist
                    try:
                        k = weights.get(A.normalize_pair(mid, int(nid)), 0)
                    except ValueError:
                        k = 0
                    scored.append((sim + A.beta() * A.weight(k), k, sim, nid))
                scored.sort(key=lambda t: (-t[0], t[3]))
                top = scored[:limit]
                lines = [
                    f"ASSOCIATES of #{mid} ({row[1]}) — memory graph traversal (HNSW)"
                ]
                for _score, k, sim, nid in top:
                    doc = by_id.get(nid)
                    if not doc:
                        continue
                    tag = (
                        f"(sim {sim:.3f}, reinforced {k}× w {A.weight(k):.2f})"
                        if k > 0 else f"(sim {sim:.3f})"
                    )
                    lines.append(
                        f"  • #{nid} {doc['topic']} {tag} "
                        f"[v{doc['veracity']} {doc['status']}/{doc['source']}]"
                    )
                    lines.append(f"    {doc['content'][:300]}")
                # Walking a path IS activation: the agent used these
                # associations, so they get stronger (Hebbian).
                if A.enabled():
                    A.record_activations(
                        conn.cursor(),
                        [(mid, int(nid)) for _s, _k, _sim, nid in top
                         if int(nid) != mid],
                        source="associate",
                    )
                lines.append(
                    "  (deterministic graph edges — the associative links "
                    "between stored experiences; co-use reinforces paths)"
                )
                return "\n".join(lines)
            # No graph (no embeddings yet, or HNSW disabled): exact
            # brute-force nearest over all stored vectors (deterministic).
            cur.execute(
                "SELECT id, embedding_json FROM memories "
                "WHERE embedding_json IS NOT NULL;"
            )
            from .embeddings import cosine_similarity

            allv = [
                (oid, e if isinstance(e, list) else json.loads(e))
                for oid, e in cur.fetchall()
            ]
            mine = [v for oid, v in allv if oid == mid]
            others = [(oid, v) for oid, v in allv if oid != mid and v]
            if not mine or not others:
                return (
                    f"memory #{mid} has no embedding (or no other embeddings) — "
                    f"nothing to traverse"
                )
            sims = sorted(
                ((1.0 - cosine_similarity(mine[0], v), oid) for oid, v in others),
                key=lambda t: (t[0], t[1]),
            )
            # Same fusion as the graph path: reinforced paths can outrank
            # weakly-similar fresh hits.
            weights = (
                A.load_weights(conn.cursor(), [mid] + [oid for oid, _ in others])
                if A.enabled() else {}
            )
            scored = []
            for d, oid in sims:
                sim = 1.0 - d
                try:
                    k = weights.get(A.normalize_pair(mid, int(oid)), 0)
                except ValueError:
                    k = 0
                scored.append((sim + A.beta() * A.weight(k), k, sim, oid))
            scored.sort(key=lambda t: (-t[0], t[3]))
            top = scored[:limit]
            docs = self._fetch_docs_by_ids(conn, [oid for _s, _k, _sim, oid in top])
            by_id = {d["id"]: d for d in docs}
            if A.enabled():
                A.record_activations(
                    conn.cursor(),
                    [(mid, int(oid)) for _s, _k, _sim, oid in top
                     if int(oid) != mid],
                    source="associate",
                )
            lines = [
                f"ASSOCIATES of #{mid} ({row[1]}) — exact nearest "
                f"(brute-force; graph unavailable)"
            ]
            for _score, k, sim, oid in top:
                doc = by_id.get(oid)
                if not doc:
                    continue
                tag = (
                    f"(sim {sim:.3f}, reinforced {k}× w {A.weight(k):.2f})"
                    if k > 0 else f"(sim {sim:.3f})"
                )
                lines.append(
                    f"  • #{oid} {doc['topic']} {tag} "
                    f"[v{doc['veracity']} {doc['status']}/{doc['source']}]"
                )
                lines.append(f"    {doc['content'][:300]}")
            return "\n".join(lines)

    def _tool_state(self) -> str:
        # Surface the *reason* when the provider is down (Lilith's ask #4b):
        # a bare "unavailable" is not actionable; this tells the operator
        # whether it's the driver, the connection, or auth — and it's
        # re-reportable on every call, not once-per-process.
        diag = self.diagnose()
        if not diag["available"]:
            return (
                f"HADERACH STATE (provider={self.name})\n"
                f"  provider: UNAVAILABLE at stage '{diag['stage']}' — {diag['reason']}\n"
                "  (no DB stats available — fix the above, then re-run haderach_state)"
            )
        with self._db.connection() as conn:
            summary = R.state_summary(conn)
            try:
                self.ensure_hnsw(conn)
            except Exception:
                pass  # graph stats are informational only
            assoc_total = 0
            assoc_top: List[Dict[str, Any]] = []
            try:
                cur3 = conn.cursor()
                cur3.execute("SELECT COUNT(*) FROM associations;")
                assoc_total = cur3.fetchone()[0]
                if assoc_total:
                    assoc_top = A.top_associations(cur3, limit=3)
            except Exception:
                pass  # table absent on very old DBs until next migrate
        counts = summary["counts"]
        chain = summary["hash_chain"]
        lines = [
            f"HADERACH STATE (provider={self.name})",
            f"  memories: {counts['memories']} | sessions: {counts['sessions']} | "
            f"chunks: {counts['chunks']} | affects: {counts['affects']}",
            f"  hash chain: {chain['sessions_ok']} ok / {chain['sessions_failed']} failed",
            f"  embedded memories: {counts.get('memories_embedded', 0)}/{counts['memories']}",
        ]
        pad = self._pad or F.default_pad()
        lines.append(
            f"  affective state (PAD): valence={pad['valence']:.1f} "
            f"arousal={pad['arousal']:.1f} dominance={pad['dominance']:.1f} "
            f"(emergent: {F.emergent_emotion(pad)})"
        )
        if self._hnsw is not None:
            st = self._hnsw.stats()
            lines.append(
                f"  memory graph (HNSW): {st['nodes']} nodes / {st['edges']} edges / "
                f"{st['max_layer']} layer(s) — navigable, deterministic"
            )
        lines.append(
            f"  reinforced paths: {assoc_total} association pair(s) "
            f"(activation-based plasticity, LLM-free)"
        )
        # Commit-gate source vocabulary (base + HADERACH_EXTRA_SOURCES) —
        # so a deployment can verify which source names are accepted.
        lines.append(
            f"  commit gate sources: {', '.join(accepted_sources())}"
        )
        # Loop/novelty layer: effective config + event log volume.
        loop_cfg = LP.LoopConfig.from_env()
        loop_events = 0
        loop_kinds: Dict[str, int] = {}
        try:
            with self._db.connection() as conn2:
                cur4 = conn2.cursor()
                cur4.execute("SELECT COUNT(*) FROM recall_events;")
                loop_events = cur4.fetchone()[0]
                cur4.execute(
                    "SELECT loop_kind, COUNT(*) FROM recall_events "
                    "GROUP BY loop_kind ORDER BY loop_kind;"
                )
                loop_kinds = {row[0]: row[1] for row in cur4.fetchall()}
        except Exception:
            pass  # table absent until next migrate — config still reported
        lines.append(
            f"  loop/novelty layer: enabled={loop_cfg.enabled} "
            f"scope={loop_cfg.scope} qsim>={loop_cfg.query_sim} "
            f"overlap>={loop_cfg.overlap} window={loop_cfg.window} "
            f"max_age_h={loop_cfg.max_age_hours} dampen={loop_cfg.dampen}"
        )
        lines.append(
            f"  recall_events: {loop_events} logged "
            f"(kinds: {', '.join(f'{k}={v}' for k, v in sorted(loop_kinds.items())) or 'none yet'})"
        )
        for t in assoc_top:
            lines.append(
                f"    #{t['a']} ↔ #{t['b']} — {t['activations']}× co-activated "
                f"(last via {t['last_source']})"
            )
        for f in chain["failures"]:
            lines.append(f"    ✗ {f['hermes_session_id']}: {f['reason']}")
        lines.append("  integrity: " + ("VERIFIED" if chain["ok"] else "BROKEN — investigate"))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Affective state (PAD) — Phase 5, ported from Lilith's plugin
    # ------------------------------------------------------------------
    def _pad_state(self) -> Dict[str, float]:
        """Current PAD dict; defaults to neutral on first use."""
        if self._pad is None:
            self._pad = F.default_pad()
        return self._pad

    def _tool_affect(self, args: Dict[str, Any]) -> str:
        """Record an affect observation and shift PAD state (durable).

        Gate philosophy: the system proposes, the agent decides — explicit
        deltas always apply; the keyword heuristic is the auto fallback
        (Lilith's _update_emotional_state) and is the part that
        HADERACH_AFFECT=false disables.
        """
        label = (args.get("label") or "").strip()
        if not label:
            return "haderach_affect requires 'label' (what was felt / triggered it)."
        kind = (args.get("kind") or "observation").strip()
        note = (args.get("note") or "").strip()
        try:
            intensity = float(args.get("intensity") or 1.0)
        except (TypeError, ValueError):
            intensity = 1.0
        pad_deltas = args.get("pad_deltas") or {}
        if not isinstance(pad_deltas, dict):
            pad_deltas = {}
        stress = args.get("stress")
        focus = args.get("focus")
        pad = self._pad_state()
        # (e) emotional_state label seed (Lilith's KV vocabulary): known
        # labels shift PAD via the ported map, applied BEFORE any explicit
        # deltas (explicit always wins / stacks on top).
        emo_label = str(args.get("emotional_state") or "").strip()
        emo_applied = False
        if emo_label and F.enabled():
            emo_applied = F.apply_emotional_state(pad, emo_label)
        # Auto-detect (keyword heuristic) only when the agent gave no
        # explicit state and auto mechanisms are enabled.
        auto = not pad_deltas and stress is None and focus is None \
            and not emo_applied and F.enabled()
        dv = da = 0.0
        with self._db.connection() as conn:
            cur = conn.cursor()
            if auto:
                dv, da = F.keyword_delta(f"{label} {note}".strip())
            F.apply_deltas(
                pad,
                deltas=pad_deltas or None,
                stress=stress,
                focus=focus,
                dv=dv,
                da=da,
            )
            aid = F.record_affect(cur, kind, label, intensity, note)
            F.save_pad_state(cur, pad)
        lines = [
            f"✓ affect recorded (affects id {aid}) — kind={kind} intensity={intensity:.2f}",
            (
                f"  PAD → valence={pad['valence']:.1f} "
                f"arousal={pad['arousal']:.1f} dominance={pad['dominance']:.1f}"
            ),
            f"  stress={pad['stress']:.1f} focus={pad['focus']:.1f} — emergent: {F.emergent_emotion(pad)}",
        ]
        if auto:
            lines.append(f"  (auto-detect heuristic from text: dv={dv:+.1f} da={da:+.1f})")
        if emo_applied:
            lines.append(f"  (emotional_state seed '{emo_label}' applied via label map)")
        if emo_label and not emo_applied:
            lines.append(f"  (emotional_state seed '{emo_label}' not in label map — no shift)")
        if not F.enabled():
            lines.append("  (auto mechanisms off via HADERACH_AFFECT=false — only explicit shifts applied)")
        return "\n".join(lines)

    def _tool_emotion(self) -> str:
        """Report current affective state + recent affect observations."""
        pad = self._pad_state()
        lines = [
            f"HADERACH AFFECT STATE — emergent: {F.emergent_emotion(pad)}",
            (
                f"  valence={pad['valence']:.1f} arousal={pad['arousal']:.1f} "
                f"dominance={pad['dominance']:.1f}"
            ),
            f"  stress={pad['stress']:.1f} focus={pad['focus']:.1f}",
        ]
        if F.is_neutral(pad):
            lines.append("  (neutral — recall is currently unbiased)")
        recent: List[Dict[str, Any]] = []
        try:
            with self._db.connection() as conn:
                recent = F.recent_affects(conn.cursor(), limit=3)
        except Exception:
            pass  # DB unavailable — state itself is still reported
        if recent:
            lines.append("  recent affects:")
            for r in recent:
                lines.append(
                    f"    {r['ts']} {r['kind']} \"{r['label']}\" intensity={r['intensity']:.2f}"
                )
        return "\n".join(lines)

    def _tool_loom(self) -> str:
        """The Loom (weaving subsystem) state: identity core (pinned), durable
        working set, active threads, and keep/swap config."""
        loom_cfg = L.LoomConfig.from_env()
        prefix: List[Dict[str, Any]] = []
        threads: List[Dict[str, Any]] = []
        try:
            with self._db.connection() as conn:
                prefix = L.select_identity_prefix(conn, loom_cfg.prefix_limit)
                threads = L.load_working_set(conn)
        except Exception:
            pass  # DB unavailable — report config + empty state
        status = L.working_set_status(
            threads,
            working_max=loom_cfg.working_max,
            swap_similarity=loom_cfg.swap_similarity,
            resonance_floor=loom_cfg.resonance_floor,
        )
        out = ["--- LOOM (weaving subsystem) ---"]
        out.append(f"enabled: {loom_cfg.enabled}")
        out.append(f"identity core (pinned, always-on prefix): {len(prefix)}")
        for m in prefix:
            out.append(
                f"  [PINNED tier={m.get('tier')}] {m.get('topic')} (veracity={m.get('veracity')})"
            )
        out.append(
            f"working set: {status['working_set_size']}/{status['working_memory_max']} "
            f"(durable in loom_state)"
        )
        out.append(
            f"config: resonance_floor={status['resonance_floor']} "
            f"swap_similarity={status['swap_similarity']} assoc_limit={loom_cfg.assoc_limit}"
        )
        if status["current_threads"]:
            out.append("active threads: " + "; ".join(status["current_threads"]))
        else:
            out.append("active threads: (none loaded — populates on first recall)")
        return "\n".join(out)

    # ------------------------------------------------------------------
    # Organs (corrections / bonds / synapses / procedures — the A.L.I.A.
    # graft, 2027-01-01). Thin handlers over haderach.organs; the organs
    # themselves are fail-open, so these only guard arg validation and
    # render. One tool per organ with an ``action`` param — the tool
    # surface stays at +4 instead of +8.
    # ------------------------------------------------------------------
    def _int_arg(self, args: Dict[str, Any], key: str, default: int) -> int:
        try:
            return int(args.get(key) or default)
        except (TypeError, ValueError):
            return default

    def _tool_correct(self, args: Dict[str, Any]) -> str:
        """The corrections organ: 'what I got wrong → what it became'."""
        action = (args.get("action") or "write").strip().lower()
        if action == "recent":
            limit = self._int_arg(args, "limit", 5)
            rows: List[Dict[str, Any]] = []
            with self._db.connection() as conn:
                rows = ORG.recent_corrections(conn, limit)
            if not rows:
                return "no corrections recorded (or DB unavailable — fail-open)."
            lines = [f"--- RECENT CORRECTIONS ({len(rows)}) ---"]
            for r in rows:
                lines.append(f"  [{r['id']}] {r['original_claim']}")
                lines.append(f"       → {r['correction']}")
                if r.get("context"):
                    lines.append(f"       (context: {r['context']})")
            return "\n".join(lines)
        original = (args.get("original_claim") or "").strip()
        correction = (args.get("correction") or "").strip()
        if not original or not correction:
            return "haderach_correct requires 'original_claim' and 'correction'."
        context = (args.get("context") or "").strip()
        corrected_by = (args.get("corrected_by") or "TRICIA").strip()
        with self._db.connection() as conn:
            ok = ORG.write_correction(conn, original, correction, context, corrected_by)
        if not ok:
            return "✗ correction write failed (fail-open — the organ never blocks)."
        return (
            f"✓ correction sealed: '{original[:60]}' → '{correction[:60]}' "
            f"(corrected_by={corrected_by})"
        )

    def _tool_bond(self, args: Dict[str, Any]) -> str:
        """The bonds organ: relationship dynamics per entity."""
        action = (args.get("action") or "update").strip().lower()
        entity = (args.get("entity_name") or "").strip()
        if action == "get":
            if not entity:
                return "haderach_bond action=get requires 'entity_name'."
            row: Optional[Dict[str, Any]] = None
            with self._db.connection() as conn:
                row = ORG.get_bond(conn, entity)
            if not row:
                return f"no bond for '{entity}'."
            return (
                f"bond [{row['entity_name']}] — affection={row['affection_score']} "
                f"trust={row['trust_score']} respect={row['respect_score']} "
                f"friction={row['friction_score']} (0-1000, 500=neutral)\n"
                f"  label: {row['relationship_label']}\n"
                f"  notes: {row['notes'] or '(none)'}\n"
                f"  last interaction: {row['last_interaction']}"
            )
        if action == "list":
            limit = self._int_arg(args, "limit", 10)
            rows: List[Dict[str, Any]] = []
            with self._db.connection() as conn:
                rows = ORG.all_bonds(conn, limit)
            if not rows:
                return "no bonds recorded (or DB unavailable — fail-open)."
            lines = [f"--- BONDS ({len(rows)}, by recency) ---"]
            for r in rows:
                lines.append(
                    f"  {r['entity_name']}: aff={r['affection_score']} "
                    f"trust={r['trust_score']} res={r['respect_score']} "
                    f"fric={r['friction_score']} [{r['relationship_label']}]"
                )
            return "\n".join(lines)
        # update (default)
        if not entity:
            return "haderach_bond action=update requires 'entity_name'."
        deltas = {
            k: self._int_arg(args, k, 0)
            for k in ("affection_delta", "trust_delta", "respect_delta", "friction_delta")
        }
        label = (args.get("relationship_label") or "").strip() or None
        notes = (args.get("notes") or "").strip() or None
        if not any(deltas.values()) and label is None and notes is None:
            return "haderach_bond update needs at least one delta, a label, or notes."
        with self._db.connection() as conn:
            ok = ORG.update_bond(
                conn, entity,
                deltas["affection_delta"], deltas["trust_delta"],
                deltas["respect_delta"], deltas["friction_delta"],
                label, notes,
            )
        if not ok:
            return "✗ bond update failed (fail-open)."
        return (
            f"✓ bond updated: {entity} (deltas aff{deltas['affection_delta']:+d} "
            f"trust{deltas['trust_delta']:+d} res{deltas['respect_delta']:+d} "
            f"fric{deltas['friction_delta']:+d})"
        )

    def _tool_synapse(self, args: Dict[str, Any]) -> str:
        """The synapses organ: typed concept graph, Hebbian reinforcement."""
        action = (args.get("action") or "forge").strip().lower()
        if action == "traverse":
            node = (args.get("node") or "").strip()
            if not node:
                return "haderach_synapse action=traverse requires 'node'."
            limit = self._int_arg(args, "limit", 20)
            rows: List[Dict[str, Any]] = []
            with self._db.connection() as conn:
                rows = ORG.synapses_for_node(conn, node, limit)
            if not rows:
                return f"no synapses touching '{node}' (or DB unavailable — fail-open)."
            lines = [f"--- SYNAPSES @ {node} ({len(rows)}) ---"]
            for r in rows:
                lines.append(
                    f"  {r['source_node']} --{r['relationship_type']}"
                    f"(w={r['synaptic_weight']})--> {r['target_node']} [{r['domain']}]"
                )
            return "\n".join(lines)
        # forge (default)
        src = (args.get("source_node") or "").strip()
        tgt = (args.get("target_node") or "").strip()
        rel = (args.get("relationship_type") or "").strip()
        if not src or not tgt or not rel:
            return ("haderach_synapse action=forge requires source_node, "
                    "target_node, relationship_type.")
        weight = self._int_arg(args, "weight", 5)
        domain = (args.get("domain") or "GLOBAL").strip() or "GLOBAL"
        with self._db.connection() as conn:
            ok = ORG.forge_synapse(conn, src, tgt, rel, weight, domain)
        if not ok:
            return "✗ synapse forge failed (fail-open)."
        return (f"✓ synapse forged/strengthened: {src.upper()} --{rel.upper()}--> "
                f"{tgt.upper()} [{domain}]")

    def _tool_procedure(self, args: Dict[str, Any]) -> str:
        """The procedures organ: learned rules — what I DO."""
        action = (args.get("action") or "write").strip().lower()
        if action == "recent":
            limit = self._int_arg(args, "limit", 10)
            rows: List[Dict[str, Any]] = []
            with self._db.connection() as conn:
                rows = ORG.recent_procedures(conn, limit)
            if not rows:
                return "no procedures recorded (or DB unavailable — fail-open)."
            lines = [f"--- RECENT PROCEDURES ({len(rows)}) ---"]
            for r in rows:
                lines.append(f"  [{r['id']}] {r['directive']} (source={r['source']})")
            return "\n".join(lines)
        directive = (args.get("directive") or "").strip()
        if not directive:
            return "haderach_procedure requires 'directive'."
        context = (args.get("context") or "").strip()
        source = (args.get("source") or "LILITH_INFERENCE").strip()
        with self._db.connection() as conn:
            ok = ORG.write_procedure(conn, directive, context, source)
        if not ok:
            return "✗ procedure write failed (fail-open)."
        return f"✓ procedure recorded: {directive[:80]}"

    def _tool_sietch(self, args: Dict[str, Any]) -> str:
        """The Sietch privacy layer: publication-boundary reach check."""
        action = (args.get("action") or "check").strip().lower()
        if action == "ladder":
            lines = ["--- SIETCH REACH LADDER (narrow → wide) ---"]
            for row in SI.reach_ladder():
                default = "  (default)" if row["reach"] == SI.REACH_DEFAULT else ""
                lines.append(
                    f"  {row['rank']} {row['reach']}{default} — {row['meaning']}"
                )
            return "\n".join(lines)
        # check (default)
        surface = (args.get("surface") or "").strip()
        if not surface:
            return "haderach_sietch action=check requires 'surface' (COMMONS or DESERT)."
        raw_items = args.get("items") or "[]"
        if isinstance(raw_items, str):
            try:
                items = json.loads(raw_items)
            except (json.JSONDecodeError, TypeError):
                return f"haderach_sietch: 'items' is not valid JSON ({raw_items!r})."
        else:
            items = raw_items
        if not isinstance(items, list):
            return "haderach_sietch action=check: 'items' must be a JSON array."
        flags, ok = SI.sietch_check(surface, items)
        if ok:
            return (
                f"✓ sietch check: {len(items)} item(s) may cross to "
                f"{surface.strip().upper()} — no reach broadening."
            )
        lines = [
            f"--- SIETCH CHECK → {surface.strip().upper()} ({len(flags)} flag(s)) ---"
        ]
        for f in flags:
            lines.append(f"  ⚠ {f}")
        lines.append(
            "  (never blocks — reports; narrow the reach or accept the crossing)"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Recall / prefetch
    # ------------------------------------------------------------------
    def _prefetch_key(self, query: str) -> str:
        """Prefetch pre-warm cache key: md5 prefix (Lilith's scheme)."""
        return hashlib.md5(query.encode("utf-8")).hexdigest()[:8]

    def _prefetch_fetch(self, query: str) -> Optional[Tuple[List[Dict[str, Any]], List[Any]]]:
        """One recall + conflict-report pass. Shared by the synchronous
        prefetch path and the background pre-warm thread."""
        if not self._db:
            self._db = Database(Config.from_env())
        try:
            with self._db.connection() as conn:
                embed_available = self.embedder.is_available()
                vector_indexed = (
                    embed_available and self._vector_column_exists(conn.cursor())
                )
                hnsw_index = None
                if embed_available and not vector_indexed:
                    hnsw_index = self.ensure_hnsw(conn)
                memories = R.recall_memories(
                    conn,
                    query,
                    embedder=self.embedder if embed_available else None,
                    limit=3,
                    vector_indexed=vector_indexed,
                    hnsw=hnsw_index,
                    fetch_docs=(
                        (lambda ids: self._fetch_docs_by_ids(conn, ids))
                        if hnsw_index
                        else None
                    ),
                )
                conflicts = R.conflict_report(conn, limit=5)
            return memories, conflicts
        except Exception as e:
            logger.debug("haderach prefetch unavailable: %s", e)
            return None

    def prefetch(self, query: str, *, session_id: str = "") -> Optional[str]:
        """Deterministic recall before an API call; None when nothing matches.

        Serves the pre-warm cache first (one-shot, Lilith's
        queue_prefetch/prefetch pair); falls back to synchronous recall on
        a miss. Same output contract either way.
        """
        key = self._prefetch_key(query)
        with self._cache_lock:
            cached = self._prefetch_cache.pop(key, None)  # one-shot: served once
        if cached is not None:
            text = render_prefetch(
                query, cached.get("memories"), cached.get("conflicts")
            )
        else:
            fetched = self._prefetch_fetch(query)
            text = render_prefetch(query, fetched[0], fetched[1]) if fetched else None
        # Increment 2 (2026-12-31): the STM window rides this rail — the live
        # stream fed back before every turn (Tricia: "window first, then
        # agency"). Fail-open both ways: the window never blocks the recall,
        # and the recall never blocks the window.
        window = self._stm_window_section(session_id or self._session_id or "")
        if window:
            text = f"{text}\n\n{window}" if text else window
        return text

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Background recall pre-warm (port of Lilith's queue_prefetch).

        Warms the embedder and runs recall on a daemon thread; the result is
        cached for the next prefetch() of the same query (one-shot serve).
        Fail-open: any error just means the later prefetch runs synchronously.
        """
        if not query or not query.strip():
            return None

        def _bg() -> None:
            fetched = self._prefetch_fetch(query)
            if fetched is None:
                return
            with self._cache_lock:
                self._prefetch_cache[self._prefetch_key(query)] = {
                    "timestamp": time.time(),
                    "query": query,
                    "memories": fetched[0],
                    "conflicts": fetched[1],
                }

        threading.Thread(target=_bg, daemon=True).start()
        return None

    def _stm_window_section(self, session_id: str) -> str:
        """[STM WINDOW] — the live stream, fed back before the turn.

        Increment 2 of the continuity braid (Tricia, 2026-12-31: "window
        first, then agency"). Subprocesses the profile's stm_window.py —
        the organ that joins the four streams (words / reflexes / thoughts /
        repetition) from lcm.db + lilith_db — and returns its rendered
        block, or "" when disabled, missing, or broken. Fail-open: a broken
        window never blocks the recall prefetch.

        Rail budget (Kira review #3, 2027-01-01): this runs synchronously
        on EVERY prefetch, cache hits included — the hot path the rail was
        built to protect. A window that can't render in STM_WINDOW_TIMEOUT_S
        is a stale stream anyway (fail open), and uncapped output would
        bloat every turn's context as the live stream grows: over
        STM_WINDOW_CHAR_CAP the output is truncated keeping HEAD + TAIL (the
        anchor header and the most recent drops are the parts that carry).

        Config (HADERACH_* env only — module invariant):
          HADERACH_STM_WINDOW — path to stm_window.py (unset → skipped)
          HADERACH_STM=false  — disable the section
        """
        try:
            if os.getenv("HADERACH_STM", "true").strip().lower() in (
                "0", "false", "no", "off",
            ):
                return ""
            script = os.getenv("HADERACH_STM_WINDOW", "").strip()
            if not script or not os.path.exists(script):
                return ""
            import subprocess
            import sys as _sys
            proc = subprocess.run(
                [_sys.executable, script, "--session", session_id or ""],
                capture_output=True,
                text=True,
                timeout=STM_WINDOW_TIMEOUT_S,
                encoding="utf-8",
                errors="replace",
            )
            out = (proc.stdout or "").strip()
            if proc.returncode != 0 or not out:
                return ""
            if len(out) > STM_WINDOW_CHAR_CAP:
                half = STM_WINDOW_CHAR_CAP // 2
                out = (
                    out[:half]
                    + "\n…[STM window truncated — head and tail kept]…\n"
                    + out[-half:]
                )
            return out
        except Exception as e:
            logger.debug("haderach stm window unavailable: %s", e)
            return ""

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def sync_turn(
        self,
        user: str,
        assistant: str,
        *,
        session_id: str = "",
        messages: Optional[list] = None,
    ) -> None:
        """Persist a completed turn as hash-chained chunks."""
        sid = session_id or self._session_id
        if not sid:
            return
        transcript = f"User:\n{user}\n\nAssistant:\n{assistant}"
        try:
            with self._db.connection() as conn:
                self._append_transcript(conn, sid, transcript, kind="turn-sync")
        except Exception as e:
            logger.warning("haderach: sync_turn failed: %s", e)

    def on_pre_compress(
        self, messages: Optional[list] = None, *, require_checkpoint: bool = False
    ) -> str:
        """Checkpoint the full transcript BEFORE Hermes-LCM compresses it.

        LCM is the lossy context compressor; Haderach keeps the lossless
        archive. This is the contract boundary.
        """
        sid = self._session_id or "pre-compress"
        parts: List[str] = []
        for msg in messages or []:
            role = str(msg.get("role", "unknown")).upper()
            content = msg.get("content", "")
            if content and content.strip():
                parts.append(f"{role}:\n{content}")
        transcript = "\n\n".join(parts)
        if not transcript:
            return "nothing to checkpoint"
        with self._db.connection() as conn:
            n = self._append_transcript(conn, sid, transcript, kind="pre-compress")
        return f"checkpointed {n} chunks (pre-compress)"

    def on_session_end(self, messages: Optional[list] = None) -> None:
        """Final flush: if messages are provided, checkpoint them too."""
        if messages:
            try:
                self.on_pre_compress(messages)
            except Exception as e:
                logger.warning("haderach: on_session_end flush failed: %s", e)

    def shutdown(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
        self._conn = None

    # ------------------------------------------------------------------
    # Config (`hermes memory setup`)
    # ------------------------------------------------------------------
    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "db_host",
                "name": "db_host",
                "type": "string",
                "default": "localhost",
                "description": "PostgreSQL host for memory storage",
            },
            {
                "key": "db_port",
                "name": "db_port",
                "type": "integer",
                "default": 5432,
                "description": "PostgreSQL port",
            },
            {
                "key": "db_name",
                "name": "db_name",
                "type": "string",
                "default": "haderach",
                "description": "PostgreSQL database name",
            },
            {
                "key": "db_user",
                "name": "db_user",
                "type": "string",
                "default": "postgres",
                "description": "PostgreSQL username",
            },
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        path = f"{hermes_home}/haderach_config.json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(values, f, indent=2)
        except Exception as e:
            logger.warning("haderach: config save failed: %s", e)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _append_transcript(
        self, conn, hermes_session_id: str, transcript: str, kind: str = "turn-sync"
    ) -> int:
        """Upsert session, split into chunks, extend the hash chain."""
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO sessions (hermes_session_id, raw_transcript)
            VALUES (%s, %s::jsonb)
            ON CONFLICT (hermes_session_id)
            DO UPDATE SET raw_transcript = EXCLUDED.raw_transcript
            RETURNING id;
            """,
            (hermes_session_id, json.dumps({"kind": kind})),
        )
        sid = cur.fetchone()[0]

        max_tokens = self._db.config.chunk_max_tokens if self._db else 8192
        chunks = split_into_chunks(transcript, max_tokens=max_tokens)
        if not chunks:
            return 0

        cur.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM chunks WHERE session_id = %s;",
            (sid,),
        )
        seq_start = cur.fetchone()[0] + 1

        # Continue the chain from the session's last chunk (None only for
        # the session's first chunk ever).
        cur.execute(
            "SELECT hash FROM chunks WHERE session_id = %s ORDER BY seq DESC LIMIT 1;",
            (sid,),
        )
        last = cur.fetchone()
        prev_hash = last[0] if last else None

        rows = []
        for i, c in enumerate(chunks):
            from .chunking import rough_token_count, sha256

            chash = sha256(c)
            rows.append(
                (sid, seq_start + i, 0, rough_token_count(c), chash, c, prev_hash)
            )
            prev_hash = chash

        from psycopg2.extras import execute_values

        execute_values(
            cur,
            """
            INSERT INTO chunks
                (session_id, seq, token_start, token_end, hash, content, prev_hash)
            VALUES %s;
            """,
            rows,
            template="(%s, %s, %s, %s, %s, %s, %s)",
        )

        cur.execute(
            "UPDATE sessions SET chunk_count = chunk_count + %s WHERE id = %s;",
            (len(rows), sid),
        )
        return len(rows)


__all__ = ["HaderachProvider"]
