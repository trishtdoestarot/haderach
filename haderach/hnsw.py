"""HNSW — Hierarchical Navigable Small World graph over stored memory
embeddings. The navigable memory graph.

Algorithm: Malkov & Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs"
(arXiv:1603.09320).

Why this system has it
----------------------
Using HNSW as the memory's associative substrate — not merely as a speed
up — was this system's original design choice. It is the mechanism the
Gelembjuk memory-system theory (gelembjuk.com, "Where and How AI
Self-Consciousness Could Emerge", 2025-11-20) calls for without naming:
reflection records must be selectable "weighted by ... their associative
links within the memory graph", and retrieval must navigate experience
rather than only match similarity. Concretely:

- each stored memory (with embedding) is a node;
- layer-0 edges ARE the associative links between experiences;
- higher layers are navigation highways (log-scale search);
- ``neighbors()`` is direct graph traversal — the reflection/association
  primitive the LLM can drive, deterministically and LLM-free.

Properties that matter here
---------------------------
- pure Python, stdlib only (math/random/heapq) — no hnswlib, no native
  extension, no new dependency;
- deterministic: seeded RNG for level assignment, ties broken by node id,
  so the same corpus always yields the same graph;
- approximate by construction (ANN): recall@k can be < 100%. The exact
  reference tier remains brute-force cosine (recall.recall_memories_cosine);
- vectors live in Postgres (``memories.embedding_json`` is canonical).
  The graph is a derived, rebuildable index: losing it costs speed, not
  data.
"""
from __future__ import annotations

import heapq
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .embeddings import cosine_similarity

# (distance, node_id) pair
Hit = Tuple[float, Any]


def _coerce_id(key: Any) -> Any:
    """Coerce a JSON-stringified node id back to int when it is a plain
    integer (memory ids are ints; ``json`` stringifies object keys on a
    round-trip). Non-numeric ids pass through unchanged, so string ids and
    int ids both survive a serialize/deserialize cycle consistently."""
    if isinstance(key, str) and key.isdigit():
        return int(key)
    return key


class HnswIndex:
    """A navigable small-world graph over (node_id -> vector) items.

    Parameters
    ----------
    m: max edges per node per layer (layer 0 uses 2*m). Default 16, the
       paper's recommendation for high-dimensional data.
    ef_construction: candidate pool width during insertion. Higher =
       better recall, slower build. Default 64 is ample for personal-corpus
       scale.
    seed: RNG seed for level assignment. Fixed default keeps rebuilds
       byte-for-byte reproducible.
    """

    def __init__(self, m: int = 16, ef_construction: int = 64, seed: int = 20261229):
        if m < 1:
            raise ValueError("m must be >= 1")
        if ef_construction < 1:
            raise ValueError("ef_construction must be >= 1")
        self.m = int(m)
        self.m0 = 2 * self.m
        self.ef_construction = int(ef_construction)
        self.mL = 1.0 / math.log(max(self.m, 2))
        self._rng = random.Random(seed)

        self.nodes: Dict[Any, List[float]] = {}
        self.levels: Dict[Any, int] = {}
        # (private: the public method is ``neighbors()``)
        self._neighbors: Dict[Any, Dict[int, List[Any]]] = {}
        self.entry: Optional[Any] = None
        self.max_layer: int = -1

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    @staticmethod
    def _distance(a: Sequence[float], b: Sequence[float]) -> float:
        """Cosine distance in [0, 2]; 1.0 for degenerate pairs (deterministic)."""
        return 1.0 - cosine_similarity(a, b)

    def _random_level(self) -> int:
        """Exponential level distribution: P(level = l) ~ q^l, q = e^-mL."""
        u = self._rng.random()
        if u <= 0.0:
            u = 1e-12
        return int(math.floor(-math.log(u) * self.mL))

    # ------------------------------------------------------------------
    # Neighbor selection (hnswlib heuristic)
    # ------------------------------------------------------------------
    def _select_neighbors(self, candidates: List[Hit], m_max: int) -> List[Hit]:
        """Pick up to m_max neighbors from distance-sorted candidates.

        Standard HNSW heuristic: a candidate is skipped when it is closer
        to an already-selected neighbor than to the query itself — this
        prunes redundant (near-duplicate) edges and keeps the graph
        navigable. Deterministic: candidate order and comparisons are
        total (ties by node id).
        """
        selected: List[Hit] = []
        for d_q, cid in candidates:
            if len(selected) >= m_max:
                break
            redundant = any(
                self._distance(self.nodes[cid], self.nodes[sid]) < d_q
                for _d_s, sid in selected
            )
            if not redundant:
                selected.append((d_q, cid))
        if len(selected) < m_max:
            chosen = {sid for _d, sid in selected}
            for d_q, cid in candidates:
                if len(selected) >= m_max:
                    break
                if cid not in chosen:
                    selected.append((d_q, cid))
                    chosen.add(cid)
        return selected[:m_max]

    def _prune(self, node_id: Any, layer: int, m_max: int) -> None:
        """Re-select a neighbor list that grew past capacity."""
        cur = self._neighbors[node_id][layer]
        cands = sorted(
            (self._distance(self.nodes[node_id], self.nodes[n]), n) for n in cur
        )
        sel = self._select_neighbors(cands, m_max)
        self._neighbors[node_id][layer] = [n for _d, n in sel]

    # ------------------------------------------------------------------
    # Layer search
    # ------------------------------------------------------------------
    def _search_layer(self, ep: Any, query: Sequence[float], ef: int, layer: int) -> List[Hit]:
        """Best-first search within one layer; returns up to ``ef`` closest
        (distance, id) pairs, sorted by (distance, id)."""
        d_ep = self._distance(self.nodes[ep], query)
        visited = {ep}
        candidates: List[Hit] = [(d_ep, ep)]   # min-heap
        results: List[Hit] = [(-d_ep, ep)]     # max-heap via negated distance
        while candidates:
            d_c, c = heapq.heappop(candidates)
            farthest_d = -results[0][0]
            if d_c > farthest_d and len(results) >= ef:
                break
            for nb in self._neighbors.get(c, {}).get(layer, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                d_nb = self._distance(self.nodes[nb], query)
                farthest_d = -results[0][0]
                if len(results) < ef or d_nb < farthest_d:
                    heapq.heappush(candidates, (d_nb, nb))
                    heapq.heappush(results, (-d_nb, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
        out = [(-d, i) for d, i in results]
        out.sort(key=lambda t: (t[0], t[1]))
        return out

    def _greedy(self, ep: Any, query: Sequence[float], layer: int) -> Any:
        """Single-best descent within one layer (used above the target layer)."""
        cur = ep
        while True:
            d_cur = self._distance(self.nodes[cur], query)
            best: Optional[Hit] = None
            for nb in self._neighbors.get(cur, {}).get(layer, ()):
                d_nb = self._distance(self.nodes[nb], query)
                if best is None or d_nb < best[0] or (d_nb == best[0] and nb < best[1]):
                    best = (d_nb, nb)
            if best is not None and best[0] < d_cur:
                cur = best[1]
            else:
                return cur

    # ------------------------------------------------------------------
    # Build / insert
    # ------------------------------------------------------------------
    def add(self, node_id: Any, vector: Sequence[float]) -> None:
        """Insert (idempotent for an existing id — the vector is kept as-is)."""
        if node_id in self.nodes:
            return
        vector = [float(x) for x in vector]
        level = self._random_level()
        self.nodes[node_id] = vector
        self.levels[node_id] = level
        self._neighbors[node_id] = {l: [] for l in range(level + 1)}

        if self.entry is None:
            self.entry = node_id
            self.max_layer = level
            return

        ep = self.entry
        for lc in range(self.max_layer, level, -1):
            ep = self._greedy(ep, vector, lc)

        for lc in range(min(level, self.max_layer), -1, -1):
            found = self._search_layer(ep, vector, self.ef_construction, lc)
            m_max = self.m0 if lc == 0 else self.m
            sel = self._select_neighbors(found, m_max)
            self._neighbors[node_id][lc] = [nid for _d, nid in sel]
            for _d, nid in sel:
                layers = self._neighbors.setdefault(nid, {})
                lst = layers.setdefault(lc, [])
                if node_id not in lst:
                    lst.append(node_id)
                if len(lst) > m_max:
                    self._prune(nid, lc, m_max)

        if level > self.max_layer:
            self.entry = node_id
            self.max_layer = level

    def build_from(self, items: Sequence[Tuple[Any, Sequence[float]]]) -> "HnswIndex":
        """Bulk build from (node_id, vector) pairs (ids in given order)."""
        for node_id, vector in items:
            self.add(node_id, vector)
        return self

    @classmethod
    def build_exact_knn(
        cls, items: Sequence[Tuple[Any, Sequence[float]]], k: int = 32
    ) -> Optional["HnswIndex"]:
        """Exact layer-0 k-NN graph, built with numpy when available.

        For corpora where the graph is the *traversal* substrate (the
        pgvector path serves search in SQL and only needs ``neighbors()``),
        an exact all-pairs top-k build is both faster and at least as good
        as incremental HNSW insertion: one chunked matrix product over
        normalized float32 vectors replaces thousands of Python-level
        insertion searches (a 22k x 768-dim corpus builds in seconds, not
        minutes).

        Deterministic: each node's neighbor list is its exact top-k by
        cosine similarity, ties broken by node id. Layer-0 only
        (``max_layer == 0``); ``neighbors()`` and best-first ``search()``
        work unchanged on a single-layer graph.

        Returns ``None`` when numpy is unavailable or ``items`` is empty,
        so callers fall back to :meth:`build_from`.
        """
        if not items:
            return None
        try:
            import numpy as np
        except ImportError:
            return None
        ids = [nid for nid, _ in items]
        n = len(ids)
        k_eff = max(0, min(int(k), n - 1))
        V = np.array([list(map(float, v)) for _, v in items], dtype=np.float32)
        if V.size == 0:
            return None
        norms = np.linalg.norm(V, axis=1)
        norms[norms == 0] = 1.0
        Vn = V / norms[:, None]

        idx = cls()
        idx.entry = ids[0]
        idx.max_layer = 0
        for nid, vec in items:
            idx.nodes[nid] = [float(x) for x in vec]
            idx.levels[nid] = 0
            idx._neighbors[nid] = {0: []}

        int_ids = all(isinstance(i, int) and not isinstance(i, bool) for i in ids)
        id_arr = np.array(ids, dtype=np.int64) if int_ids else None
        if k_eff == 0:
            return idx

        block = 1024
        for start in range(0, n, block):
            sim = Vn[start : start + block] @ Vn.T
            b = sim.shape[0]
            for r in range(b):
                sim[r, start + r] = -2.0  # exclude self
                row = sim[r]
                part = np.argpartition(-row, k_eff)[:k_eff]
                if id_arr is not None:
                    # deterministic order: similarity desc, then node id asc
                    order = np.lexsort((id_arr[part], -row[part]))
                    sel = part[order].tolist()
                else:
                    sel = [int(i) for i in part[np.argsort(-row[part], kind="stable")]]
                idx._neighbors[ids[start + r]][0] = [
                    ids[int(p)] for p in sel
                ]
        return idx

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------
    def search(self, query: Sequence[float], k: int = 5, ef: Optional[int] = None) -> List[Hit]:
        """Approximate k-nearest search. Returns (distance, id) sorted by
        (distance, id). Empty when the index is empty."""
        if self.entry is None:
            return []
        if ef is None:
            ef = max(k, 16)
        ep = self.entry
        for lc in range(self.max_layer, 0, -1):
            ep = self._greedy(ep, query, lc)
        found = self._search_layer(ep, query, max(ef, k), 0)
        return found[:k]

    def neighbors(self, node_id: Any, layer: int = 0, limit: Optional[int] = None) -> List[Hit]:
        """Graph traversal: the stored edges of a node at a given layer,
        sorted by (distance, id). This is the associative recall primitive
        — deterministic, LLM-free navigation of the memory graph."""
        if node_id not in self.nodes:
            return []
        lst = self._neighbors.get(node_id, {}).get(layer, [])
        ordered = sorted(
            (self._distance(self.nodes[node_id], self.nodes[n]), n) for n in lst
        )
        if limit is not None:
            ordered = ordered[:limit]
        return ordered

    # ------------------------------------------------------------------
    # Introspection / persistence
    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self.nodes)

    def edge_count(self) -> int:
        return sum(len(v) for layers in self._neighbors.values() for v in layers.values())

    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": self.size,
            "edges": self.edge_count(),
            "max_layer": max(0, self.max_layer + 1),
            "m": self.m,
            "ef_construction": self.ef_construction,
        }

    def to_dict(self, include_vectors: bool = False) -> Dict[str, Any]:
        """Serializable form. Vectors are optional — Postgres holds the
        canonical copy, so the graph normally serializes edges only.
        Keys stay native (json.dumps stringifies int keys automatically on
        true JSON serialization)."""
        return {
            "m": self.m,
            "ef_construction": self.ef_construction,
            "entry": self.entry,
            "max_layer": self.max_layer,
            "levels": dict(self.levels),
            "neighbors": {
                k: {l: v for l, v in layers.items()}
                for k, layers in self._neighbors.items()
            },
            "vectors": {k: v for k, v in self.nodes.items()} if include_vectors else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], items: Optional[Sequence[Tuple[Any, Sequence[float]]]] = None) -> "HnswIndex":
        """Rehydrate. If the dict lacks vectors, supply ``items`` (id, vector)
        pairs to attach — e.g. straight from Postgres."""
        idx = cls(m=d.get("m", 16), ef_construction=d.get("ef_construction", 64))
        vectors = d.get("vectors")
        if vectors:
            for k, v in vectors.items():
                idx.nodes[_coerce_id(k)] = [float(x) for x in v]
        elif items:
            for node_id, vector in items:
                idx.nodes[node_id] = [float(x) for x in vector]
        idx.levels = {
            _coerce_id(k): v for k, v in d.get("levels", {}).items()
        }
        idx._neighbors = {
            _coerce_id(k): {
                int(l): [_coerce_id(n) for n in v] for l, v in layers.items()
            }
            for k, layers in d.get("neighbors", {}).items()
        }
        idx.entry = _coerce_id(d.get("entry"))
        idx.max_layer = d.get("max_layer", -1)
        return idx
