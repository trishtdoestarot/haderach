"""Hermetic tests for the durable memory-graph cache (provider.ensure_hnsw).

No DB, no model: a scripted fake cursor stands in for psycopg2, in the
test_migrate.py pattern. Pinned behavior:

  - cache key = (count, min_id, max_id, content-hash) over embedded rows
  - key match  -> load cached edges + re-attach canonical vectors,
                  NO build (restart cost = vector fetch, not 600s)
  - key mismatch / stale row -> rebuild (exact k-NN or HNSW) + persist
  - cache table absent / broken row -> fail open (rebuild, never block recall)
  - to_dict -> from_dict round-trip preserves the neighbor lists
"""
import json

import pytest

from haderach.hnsw import HnswIndex
from haderach.provider import HaderachProvider


class FakeCursor:
    def __init__(self, raise_on=None):
        self.executed = []
        self.fetchall_queue = []
        self.fetchone_queue = []
        self.raise_on = raise_on  # substring: execute() raises when SQL contains it

    def execute(self, sql, params=None):
        if self.raise_on and self.raise_on in sql:
            raise RuntimeError(f"scripted failure on: {self.raise_on}")
        self.executed.append((sql, params))

    def fetchone(self):
        if self.fetchone_queue:
            return self.fetchone_queue.pop(0)
        return None

    def fetchall(self):
        if self.fetchall_queue:
            return self.fetchall_queue.pop(0)
        return []


class FakeConn:
    def __init__(self, cur):
        self.cur = cur

    def cursor(self):
        return self.cur


def _items(n=6, dim=8):
    """Deterministic (id, vector) pairs."""
    items = []
    for i in range(n):
        vec = [0.1 * ((i * 7 + d * 3) % 11) - 0.5 for d in range(dim)]
        items.append((i + 1, vec))
    return items


def _script(cur, items, key, cache_row):
    """Script the three reads ensure_hnsw performs, in order."""
    cur.fetchall_queue.append([(mid, vec) for mid, vec in items])
    cur.fetchone_queue.append(key)  # _hnsw_cache_key
    if cache_row is not None:
        cur.fetchone_queue.append(cache_row)  # _hnsw_cache_load


# ---------------------------------------------------------------------------
# round-trip
# ---------------------------------------------------------------------------

def test_to_dict_from_dict_preserves_neighbors():
    """The cache payload (edges only) rehydrates to identical neighbor lists."""
    items = _items()
    original = HnswIndex.build_exact_knn(items, k=3)
    payload = json.loads(json.dumps(original.to_dict(include_vectors=False)))
    rehydrated = HnswIndex.from_dict(payload, items=items)
    for mid, _vec in items:
        assert rehydrated.neighbors(mid, layer=0) == original.neighbors(mid, layer=0)


# ---------------------------------------------------------------------------
# ensure_hnsw caching
# ---------------------------------------------------------------------------

def test_cache_hit_skips_build(monkeypatch):
    """Matching key -> cached edges loaded; the (expensive) build never runs."""
    items = _items()
    key = (len(items), 1, len(items), "deadbeef")
    # build the payload + expectations BEFORE patching, using the real builder
    real_idx = HnswIndex.build_exact_knn(items, k=4)
    cached_graph = real_idx.to_dict(include_vectors=False)
    cache_row = (cached_graph, *key)
    expect = real_idx.neighbors(1, layer=0)

    def no_build(items, k=32):
        raise AssertionError("build_exact_knn should NOT run on a cache hit")

    monkeypatch.setattr(HnswIndex, "build_exact_knn", staticmethod(no_build))

    cur = FakeCursor()
    _script(cur, items, key, cache_row)
    p = HaderachProvider()
    index = p.ensure_hnsw(FakeConn(cur))
    assert index is not None and index.size == len(items)
    # neighbors served from the cached edges, vectors re-attached from the store
    assert index.neighbors(1, layer=0) == expect
    # and nothing was written back
    assert not any("INSERT INTO hnsw_cache" in sql for sql, _ in cur.executed)


def test_stale_key_rebuilds_and_persists(monkeypatch):
    """Key mismatch -> rebuild (counted) + INSERT/UPSERT into hnsw_cache."""
    items = _items()
    key = (len(items), 1, len(items), "NEWHASH")
    cached_graph = HnswIndex.build_exact_knn(items, k=4).to_dict(include_vectors=False)
    cache_row = (cached_graph, len(items), 1, len(items), "OLDHASH")  # stale

    builds = {"n": 0}
    real = HnswIndex.build_exact_knn

    def counting(items, k=32):
        builds["n"] += 1
        return real(items, k)

    monkeypatch.setattr(HnswIndex, "build_exact_knn", staticmethod(counting))

    cur = FakeCursor()
    _script(cur, items, key, cache_row)
    p = HaderachProvider()
    index = p.ensure_hnsw(FakeConn(cur))
    assert builds["n"] == 1
    assert index is not None and index.size == len(items)
    saves = [(sql, params) for sql, params in cur.executed if "INSERT INTO hnsw_cache" in sql]
    assert len(saves) == 1
    _sql, params = saves[0]
    payload = json.loads(params[0])
    assert payload["neighbors"], "edges-only payload must carry the neighbor lists"
    assert (params[1], params[2], params[3], params[4]) == key


def test_cache_table_absent_fails_open(monkeypatch):
    """hnsw_cache missing (pre-migration store) -> build path, no crash."""
    items = _items()
    key = (len(items), 1, len(items), "deadbeef")
    builds = {"n": 0}
    real = HnswIndex.build_exact_knn

    def counting(items, k=32):
        builds["n"] += 1
        return real(items, k)

    monkeypatch.setattr(HnswIndex, "build_exact_knn", staticmethod(counting))

    # load's SELECT raises (table absent) -> fail open to the build path
    cur = FakeCursor(raise_on="FROM hnsw_cache")
    cur.fetchall_queue.append([(mid, vec) for mid, vec in items])
    cur.fetchone_queue.append(key)
    p = HaderachProvider()
    index = p.ensure_hnsw(FakeConn(cur))
    assert index is not None and index.size == len(items)
    assert builds["n"] == 1


def test_empty_store_returns_none():
    cur = FakeCursor()
    cur.fetchall_queue.append([])
    p = HaderachProvider()
    assert p.ensure_hnsw(FakeConn(cur)) is None


def test_in_process_cache_reused_until_store_gen_bumps():
    """Second call without a store write returns the in-process cache
    (no SQL at all)."""
    items = _items()
    cur = FakeCursor()
    _script(cur, items, None, None)  # key query returns None -> no cache layer
    p = HaderachProvider()
    first = p.ensure_hnsw(FakeConn(cur))
    executed_after_first = len(cur.executed)
    second = p.ensure_hnsw(FakeConn(FakeCursor()))
    assert second is first
    assert first is not None
    p._store_gen += 1  # a write happened
    cur2 = FakeCursor()
    cur2.fetchall_queue.append([(mid, vec) for mid, vec in items])
    third = p.ensure_hnsw(FakeConn(cur2))
    assert third is not None
    assert len(cur2.executed) >= 1  # cache layer consulted again (key query)
