"""Tests for the HNSW navigable memory graph (mnemosyne.hnsw).

Pure — no DB, no network, no model. Correctness is checked against
brute-force cosine ground truth, which is the exact reference tier.
"""
from __future__ import annotations

import random

import pytest

from mnemosyne import recall as R
from mnemosyne.embeddings import cosine_similarity, normalize
from mnemosyne.hnsw import HnswIndex


def _corpus(n: int, dim: int, seed: int = 7):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        v = normalize([rng.gauss(0, 1) for _ in range(dim)])
        items.append((i, v))
    return items


def _brute_topk(query, items, k):
    scored = sorted(
        ((1.0 - cosine_similarity(query, v), i) for i, v in items),
        key=lambda t: (t[0], t[1]),
    )
    return [i for _d, i in scored[:k]]


def test_search_matches_brute_force_topk():
    """With ef >> n, HNSW recall must equal exact brute-force top-k."""
    items = _corpus(n=40, dim=32)
    idx = HnswIndex(m=8, ef_construction=64).build_from(items)
    assert idx.size == 40

    rng = random.Random(99)
    for _ in range(20):
        q = normalize([rng.gauss(0, 1) for _ in range(32)])
        hnsw_top5 = [nid for _d, nid in idx.search(q, k=5, ef=128)]
        exact_top5 = _brute_topk(q, items, 5)
        assert hnsw_top5 == exact_top5, (hnsw_top5, exact_top5)


def test_build_is_deterministic():
    """Same corpus + same seed => identical graph (edges and levels)."""
    items = _corpus(n=60, dim=16, seed=3)
    a = HnswIndex(m=8, ef_construction=32, seed=42).build_from(items)
    b = HnswIndex(m=8, ef_construction=32, seed=42).build_from(items)
    assert a._neighbors == b._neighbors
    assert a.levels == b.levels
    assert a.entry == b.entry
    assert a.max_layer == b.max_layer
    # Different seed may produce a different level assignment, but search
    # must still be correct.
    c = HnswIndex(m=8, ef_construction=32, seed=43).build_from(items)
    q = normalize([0.5] * 16)
    exact = _brute_topk(q, items, 5)
    got = [nid for _d, nid in c.search(q, k=5, ef=128)]
    assert got == exact


def test_neighbors_are_genuinely_close():
    """The associative links must be real:
    (a) every node can self-retrieve through the graph (navigation works),
    (b) edge quality is genuine — the median edge distance of a node is no
        worse than the distance to its (m)-th closest vector.
    HNSW edges are a navigable subset, not the exact top-k — the exact
    reference remains brute force (see test_search_matches_brute_force_topk).
    """
    m = 8
    items = _corpus(n=50, dim=24, seed=11)
    idx = HnswIndex(m=m, ef_construction=64).build_from(items)
    for node_id in list(idx.nodes)[:10]:
        v = idx.nodes[node_id]
        # (a) self-retrieval through the graph
        self_hits = idx.search(v, k=1, ef=32)
        assert self_hits and self_hits[0][1] == node_id, (
            f"graph cannot navigate back to node {node_id} from its own vector"
        )
        # (b) median edge quality
        edges = idx.neighbors(node_id, layer=0)
        assert edges, f"node {node_id} has no layer-0 edges"
        other = [(i, vec) for i, vec in items if i != node_id]
        ranked = sorted(
            (1.0 - cosine_similarity(v, vec), i) for i, vec in other
        )
        cutoff = ranked[min(m, len(ranked) - 1)][0]
        median_edge = sorted(d for d, _nid in edges)[len(edges) // 2]
        assert median_edge <= cutoff, (
            f"median edge distance {median_edge:.4f} of node {node_id} is "
            f"farther than its {m}-th closest vector ({cutoff:.4f})"
        )


def test_add_idempotent():
    items = _corpus(n=10, dim=8)
    idx = HnswIndex(m=4).build_from(items)
    first_id, first_vec = items[0]
    idx.add(first_id, first_vec)
    idx.add(first_id, first_vec)
    assert idx.size == 10


def test_empty_and_single_node():
    idx = HnswIndex()
    assert idx.search([0.1, 0.2], k=3) == []
    assert idx.neighbors(0) == []
    idx.add(1, [1.0, 0.0])
    assert idx.size == 1
    hits = idx.search([0.9, 0.1], k=1)
    assert hits and hits[0][1] == 1


def test_zero_vector_guard():
    idx = HnswIndex(m=4)
    idx.add(1, [0.0, 0.0, 0.0])
    idx.add(2, [1.0, 0.0, 0.0])
    # degenerate pair => distance 1.0 (similarity 0.0), no crash
    hits = idx.search([0.0, 0.0, 0.0], k=2)
    assert len(hits) == 2


def test_stats_and_roundtrip():
    items = _corpus(n=25, dim=12)
    idx = HnswIndex(m=6, ef_construction=32).build_from(items)
    st = idx.stats()
    assert st["nodes"] == 25
    assert st["edges"] >= 25  # every node has at least one edge
    assert st["max_layer"] >= 1

    d = idx.to_dict()
    clone = HnswIndex.from_dict(d, items=items)
    q = normalize([0.3] * 12)
    orig = [nid for _d, nid in idx.search(q, k=5, ef=64)]
    cloned = [nid for _d, nid in clone.search(q, k=5, ef=64)]
    assert orig == cloned


def test_json_roundtrip_preserves_search():
    """A real json.dumps/loads cycle stringifies dict keys; from_dict must
    coerce node ids back to int so the rehydrated graph still navigates."""
    import json

    items = _corpus(n=25, dim=12)
    idx = HnswIndex(m=6, ef_construction=32).build_from(items)
    payload = json.loads(json.dumps(idx.to_dict(include_vectors=True)))
    rehydrated = HnswIndex.from_dict(payload)
    assert rehydrated.size == 25
    # node-id keys must be ints again, not JSON strings
    assert all(isinstance(k, int) for k in rehydrated.nodes)
    assert all(isinstance(k, int) for k in rehydrated._neighbors)
    # and the rehydrated graph navigates identically to the original
    q = items[0][1]
    orig = [nid for _d, nid in idx.search(q, k=5, ef=128)]
    got = [nid for _d, nid in rehydrated.search(q, k=5, ef=128)]
    assert got == orig


def test_recall_memories_hnsw_floor_and_order():
    """recall.recall_memories_hnsw: exact order/completeness of the ANN
    hits (floor off) and floor filtering (floor on)."""
    items = _corpus(n=12, dim=16)
    idx = HnswIndex(m=8, ef_construction=64).build_from(items)
    docs = {i: {"id": i, "topic": f"t{i}", "content": f"c{i}", "veracity": 90}
            for i, _v in items}
    fetch = lambda ids: [docs[i] for i in ids if i in docs]

    q = items[0][1]  # query = first vector itself
    hits = idx.search(q, k=5, ef=64)  # (distance, id) pairs
    assert len(hits) == 5

    out = R.recall_memories_hnsw(idx, q, fetch, limit=5, cosine_floor=0.0)
    assert [d["id"] for d in out] == [hid for _d, hid in hits], (
        "order/completeness must match the ANN hits exactly"
    )
    assert out[0]["id"] == items[0][0]

    # floor=0.999 keeps only near-identical vectors (the query itself)
    strict = R.recall_memories_hnsw(idx, q, fetch, limit=5, cosine_floor=0.999)
    assert all(d["id"] == items[0][0] for d in strict)
    assert len(strict) <= 1


def test_recall_memories_dispatch_uses_hnsw_tier():
    """recall.recall_memories routes to the HNSW tier when provided
    (and not vector_indexed), else falls back to cosine."""
    items = _corpus(n=12, dim=16)
    idx = HnswIndex(m=8, ef_construction=64).build_from(items)
    docs = {i: {"id": i, "topic": f"t{i}", "content": f"c{i}", "veracity": 90}
            for i, _v in items}

    class FakeEmbedder:
        def embed_one(self, text):
            return items[0][1]

    class FakeCursor:
        def execute(self, *a, **k):
            pass

        def fetchall(self):
            return []  # text tier: no lexical match

    class FakeConn:  # text tier returns nothing; cosine tier must not run
        def cursor(self):
            return FakeCursor()

    out = R.recall_memories(
        FakeConn(), "anything", embedder=FakeEmbedder(), limit=5,
        vector_indexed=False, hnsw=idx,
        fetch_docs=lambda ids: [docs[i] for i in ids if i in docs],
    )
    # text tier raised, so the only list is "vector" -> returned as-is
    assert out, "HNSW tier should have produced results"
    assert out[0]["id"] == items[0][0]


def test_hnsw_disabled_env():
    """MNEMOSYNE_HNSW=false => provider._hnsw_enabled() is False."""
    import os

    from mnemosyne.provider import MnemosyneProvider

    p = MnemosyneProvider()
    old = os.environ.get("MNEMOSYNE_HNSW")
    try:
        os.environ["MNEMOSYNE_HNSW"] = "false"
        assert p._hnsw_enabled() is False
        os.environ["MNEMOSYNE_HNSW"] = "auto"
        assert p._hnsw_enabled() is True
    finally:
        if old is None:
            os.environ.pop("MNEMOSYNE_HNSW", None)
        else:
            os.environ["MNEMOSYNE_HNSW"] = old
