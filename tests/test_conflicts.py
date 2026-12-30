"""Unit tests for conflict / supersession logic (pure, no DB, no model)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mnemosyne import conflicts as C  # noqa: E402
from mnemosyne.recall import annotate_supersession  # noqa: E402


def test_classify_bands():
    assert C.classify_relationship(0.9) == "near_duplicate"
    assert C.classify_relationship(0.8) == "near_duplicate"
    assert C.classify_relationship(C.NEAR_DUP_FLOOR) == "near_duplicate"
    assert C.classify_relationship(0.6) == "distinct"
    assert C.classify_relationship(0.44) == "distinct"


def test_find_near_duplicates_filters_and_orders():
    # query vector; candidates with varying cosine
    q = [1.0, 0.0, 0.0]
    candidates = [
        (1, [0.99, 0.14, 0.0]),   # sim ~0.99 -> flag
        (2, [0.7, 0.7, 0.0]),     # sim 0.7  -> below default floor
        (3, [0.95, 0.31, 0.0]),   # sim ~0.95 -> flag
        (4, [0.0, 1.0, 0.0]),     # sim 0    -> no
    ]
    hits = C.find_near_duplicates(q, candidates)
    assert [h["id"] for h in hits] == [1, 3]
    assert hits[0]["similarity"] >= hits[1]["similarity"]


def test_find_near_duplicates_excludes_and_caps():
    q = [1.0, 0.0]
    candidates = [(i, [1.0, 0.0]) for i in range(1, 9)]  # all sim=1.0
    hits = C.find_near_duplicates(q, candidates, exclude_id=2, max_flags=3)
    assert len(hits) == 3
    assert 2 not in [h["id"] for h in hits]
    # deterministic: id-ascending within equal similarity
    assert [h["id"] for h in hits] == [1, 3, 4]


def test_supersession_pair_payload():
    p = C.supersession_pair(new_id=17, old_id=4)
    assert p["supersedes_id"] == 4
    assert p["superseded_by_id"] == 17


def test_annotate_supersession_old_and_new_sides():
    rows = {
        4: {"id": 4, "topic": "deploy-window", "ts": "2026-12-28T00:00:00Z"},
        17: {"id": 17, "topic": "deploy-window-v2", "ts": "2026-12-29T00:00:00Z"},
    }
    fetcher = lambda mid: rows.get(mid)  # noqa: E731
    memories = [
        {"id": 4, "supersedes_id": None, "superseded_by_id": 17,
         "related_near_dups": []},
        {"id": 17, "supersedes_id": 4, "superseded_by_id": None,
         "related_near_dups": [42]},
        {"id": 99, "supersedes_id": None, "superseded_by_id": None,
         "related_near_dups": []},
    ]
    out = annotate_supersession(memories, fetcher)
    by_id = {m["id"]: m for m in out}
    assert by_id[4]["_superseded_by"]["id"] == 17
    assert by_id[4]["_superseded_by"]["topic"] == "deploy-window-v2"
    assert by_id[17]["_supersedes"]["id"] == 4
    assert by_id[17]["_near_dups"] == [42]
    assert "_superseded_by" not in by_id[99]
    assert "_supersedes" not in by_id[99]
    assert "_near_dups" not in by_id[99]


def test_annotate_supersession_tolerates_missing_and_errors():
    memories = [
        {"id": 1, "supersedes_id": 999, "superseded_by_id": None,
         "related_near_dups": []},
    ]
    # fetcher that raises — must not propagate
    def boom(mid):
        raise RuntimeError("db down")

    out = annotate_supersession(memories, boom)
    assert "_supersedes" not in out[0]
