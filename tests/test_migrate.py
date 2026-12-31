"""Hermetic tests for haderach/migrate.py (export/import payload).

No DB, no network, no model. A scripted fake cursor stands in for psycopg2:
  - execute() records SQL + params
  - fetchone()/fetchall() pop from a scripted result queue
  - rowcount is settable per execute (association upserts)

Pinned behavior:
  - export_payload: marker, ts isoformat, counts, optional sections
  - import_payload: id remapping, supersession link re-link (incl. forward
    refs), idempotent skip on (topic, content), association remap a<b,
    state upserts, fail-open per bad row, marker validation
  - render_report: pure strings
"""
import json

import pytest

from haderach import migrate as M


class FakeCursor:
    def __init__(self):
        self.executed = []          # list of (sql, params)
        self.fetchone_queue = []    # scripted fetchone results
        self.fetchall_queue = []    # scripted fetchall results
        self.rowcount = 1

    def execute(self, sql, params=None):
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
    def __init__(self):
        self.cur = FakeCursor()

    def cursor(self):
        return self.cur


# ---------------------------------------------------------------------------
# export_payload
# ---------------------------------------------------------------------------

def test_export_payload_shape():
    conn = FakeConn()
    c = conn.cur
    # memories SELECT (first execute), associations SELECT (second)
    c.fetchall_queue.append([
        (1, "2026-12-01T00:00:00+00:00", "topic-a", "content-a", "USER",
         "FACT", "DOMAIN", "PERSISTENT", 90, "", {"k": 1}, [0.1, 0.2],
         None, 2, [3]),
    ])
    c.fetchall_queue.append([
        (1, 2, 3, "recall"),
    ])
    p = M.export_payload(conn, with_state=False, with_associations=True)
    assert p["haderach_export"] == M.EXPORT_MARKER
    assert p["counts"]["memories"] == 1
    assert p["counts"]["associations"] == 1
    m = p["memories"][0]
    assert m["id"] == 1
    assert m["superseded_by_id"] == 2
    assert m["related_near_dups"] == [3]
    assert m["embedding_json"] == [0.1, 0.2]
    assert p["associations"] == [{"a": 1, "b": 2, "activations": 3,
                                  "last_source": "recall"}]


def test_export_payload_ts_isoformat():
    from datetime import datetime, timezone
    conn = FakeConn()
    c = conn.cur
    c.fetchall_queue.append([
        (1, datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc), "t", "c",
         "USER", "FACT", "DOMAIN", "PERSISTENT", 90, "", {}, None,
         None, None, []),
    ])
    p = M.export_payload(conn)
    assert p["memories"][0]["ts"] == "2026-12-01T12:00:00+00:00"


def test_export_payload_state_section():
    conn = FakeConn()
    c = conn.cur
    c.fetchall_queue.append([])      # memories
    c.fetchall_queue.append([])      # associations
    c.fetchall_queue.append([(55.0, 60.0, 50.0, 5.0, 95.0, "joy")])  # pad
    c.fetchall_queue.append([([{"id": 1}], "swap")])                  # loom
    p = M.export_payload(conn, with_state=True)
    assert p["state"]["pad_state"]["valence"] == 55.0
    assert p["state"]["pad_state"]["emergent"] == "joy"
    assert p["state"]["loom_state"]["last_swap_action"] == "swap"


# ---------------------------------------------------------------------------
# import_payload — id remapping + links
# ---------------------------------------------------------------------------

def test_import_remaps_ids_and_links():
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 10, "topic": "t1", "content": "c1", "source": "USER",
             "status": "FACT", "scope": "DOMAIN", "tier": "PERSISTENT",
             "veracity": 90},
            {"id": 11, "topic": "t2", "content": "c2", "source": "USER",
             "status": "FACT", "scope": "DOMAIN", "tier": "PERSISTENT",
             "veracity": 80, "supersedes_id": 10},
        ],
    }
    conn = FakeConn()
    c = conn.cur
    # dedup checks (None = not present) then INSERT ... RETURNING id
    c.fetchone_queue.extend([None, (200,), None, (201,)])

    rep = M.import_payload(conn, payload)
    assert rep["inserted"] == 2
    # link UPDATE: supersedes_id = new id of old 10 (200), on new row 201
    updates = [(sql, params) for sql, params in c.executed
               if "UPDATE memories SET supersedes_id" in sql]
    assert len(updates) == 1
    assert updates[0][1] == (200, 201)
    assert rep["links_relinked"] == 1
    assert rep["links_dropped"] == 0


def test_import_forward_reference_resolves():
    """Target imports AFTER the referencing row — must still re-link."""
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 1, "topic": "t1", "content": "c1", "supersedes_id": 2},
            {"id": 2, "topic": "t2", "content": "c2"},
        ],
    }
    conn = FakeConn()
    conn.cur.fetchone_queue.extend([None, (100,), None, (101,)])
    rep = M.import_payload(conn, payload)
    assert rep["inserted"] == 2
    updates = [(sql, params) for sql, params in conn.cur.executed
               if "UPDATE memories SET supersedes_id" in sql]
    assert updates[0][1] == (101, 100)  # old 2 -> new 101, on new row 100
    assert rep["links_relinked"] == 1
    assert rep["links_dropped"] == 0


def test_import_link_target_not_in_payload_dropped():
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 1, "topic": "t1", "content": "c1", "supersedes_id": 99},
        ],
    }
    conn = FakeConn()
    conn.cur.fetchone_queue.extend([None, (100,)])
    rep = M.import_payload(conn, payload)
    assert rep["links_dropped"] == 1
    assert rep["links_relinked"] == 0


def test_import_idempotent_skip_existing():
    """Same (topic, content) already in destination -> skipped, old id mapped
    onto the existing row so links still re-link."""
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 50, "topic": "dup", "content": "same content"},
            {"id": 51, "topic": "t2", "content": "c2", "supersedes_id": 50},
        ],
    }
    conn = FakeConn()
    c = conn.cur
    # 'dup': dedup SELECT 1 -> (1,) found; SELECT id, related_near_dups -> (77, [])
    # 't2':  dedup SELECT 1 -> None (not present); INSERT RETURNING id -> (200,)
    c.fetchone_queue.extend([(1,), (77, []), None, (200,)])

    rep = M.import_payload(conn, payload)
    assert rep["inserted"] == 1
    assert rep["skipped_existing"] == 1
    updates = [(sql, params) for sql, params in c.executed
               if "UPDATE memories SET supersedes_id" in sql]
    assert updates[0][1] == (77, 200)  # existing id 77 as link target


def test_import_invalid_row_skipped_fail_open():
    payload = {
        "haderach_export": 1,
        "memories": [
            {"no_topic": True},                                   # bad row
            {"id": 1, "topic": "t1", "content": "c1"},            # good row
        ],
    }
    conn = FakeConn()
    conn.cur.fetchone_queue.extend([None, (100,)])
    rep = M.import_payload(conn, payload)
    assert rep["skipped_invalid"] == 1
    assert rep["inserted"] == 1


def test_import_requires_marker():
    with pytest.raises(ValueError):
        M.import_payload(FakeConn(), {"memories": []})
    with pytest.raises(ValueError):
        M.import_payload(FakeConn(), {"haderach_export": 2})


def test_import_skipped_duplicate_merges_near_dup_links():
    """A duplicate row's near-dup links merge into the surviving row
    (fidelity: migration must not silently drop links)."""
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 10, "topic": "a", "content": "ca"},           # inserted -> 100
            {"id": 11, "topic": "dup", "content": "same",
             "related_near_dups": [10]},                          # dup of existing id 77
        ],
    }
    conn = FakeConn()
    c = conn.cur
    # a: dedup None; INSERT -> (100,)
    # dup: dedup (1,); SELECT id, related_near_dups -> (77, [90])
    # pass-2 union check for dup: SELECT related_near_dups -> ([90, 100])
    c.fetchone_queue.extend([None, (100,), (1,), (77, [90]), ([90, 100],)])
    rep = M.import_payload(conn, payload)
    assert rep["inserted"] == 1
    assert rep["skipped_existing"] == 1
    upd = [(sql, params) for sql, params in c.executed
           if "UPDATE memories SET related_near_dups" in sql]
    assert len(upd) == 1
    assert upd[0][1] == ([90, 100], 77)  # merged, order-preserving
    assert rep["links_relinked"] >= 1


# ---------------------------------------------------------------------------
# import_payload — associations + state
# ---------------------------------------------------------------------------

def test_import_associations_remap_sorted():
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 1, "topic": "a", "content": "ca"},
            {"id": 2, "topic": "b", "content": "cb"},
        ],
        # note: a > b intentionally — must be normalized to (new1, new2)
        "associations": [{"a": 2, "b": 1, "activations": 4,
                          "last_source": "recall"}],
    }
    conn = FakeConn()
    c = conn.cur
    c.fetchone_queue.extend([None, (10,), None, (11,)])
    rep = M.import_payload(conn, payload)
    ins = [(sql, params) for sql, params in c.executed
           if "INSERT INTO associations" in sql]
    assert ins[0][1][:2] == (10, 11)
    assert rep["associations_inserted"] == 1


def test_import_association_one_end_missing_skipped():
    payload = {
        "haderach_export": 1,
        "memories": [{"id": 1, "topic": "a", "content": "ca"}],
        "associations": [{"a": 1, "b": 999, "activations": 1}],
    }
    conn = FakeConn()
    conn.cur.fetchone_queue.extend([None, (10,)])
    rep = M.import_payload(conn, payload)
    assert rep["associations_skipped"] == 1
    assert rep["associations_inserted"] == 0


def test_import_state_upserts():
    payload = {
        "haderach_export": 1,
        "memories": [],
        "state": {
            "pad_state": {"valence": 40.0, "arousal": 55.0, "dominance": 50.0,
                          "stress": 1.0, "focus": 90.0, "emergent": "calm"},
            "loom_state": {"working_set": [{"id": 1}], "last_swap_action": "swap"},
        },
    }
    conn = FakeConn()
    rep = M.import_payload(conn, payload)
    c = conn.cur
    assert rep["state_imported"] is True
    assert any("INSERT INTO pad_state" in sql for sql, _ in c.executed)
    assert any("INSERT INTO loom_state" in sql for sql, _ in c.executed)


def test_import_preserves_veracity_and_provenance():
    """Fidelity: veracity/provenance pass through, not re-gated."""
    payload = {
        "haderach_export": 1,
        "memories": [
            {"id": 1, "topic": "t", "content": "c", "source": "USER",
             "status": "LESSON", "scope": "GLOBAL", "tier": "SACRED",
             "veracity": 77},
        ],
    }
    conn = FakeConn()
    conn.cur.fetchone_queue.extend([None, (100,)])
    M.import_payload(conn, payload)
    insert = next((sql, params) for sql, params in conn.cur.executed
                  if "INSERT INTO memories" in sql)
    # params: ts, topic, content, source, status, scope, tier, veracity, ...
    assert insert[1][3] == "USER"
    assert insert[1][4] == "LESSON"
    assert insert[1][5] == "GLOBAL"
    assert insert[1][6] == "SACRED"
    assert insert[1][7] == 77


# ---------------------------------------------------------------------------
# render_report
# ---------------------------------------------------------------------------

def test_render_report_strings():
    rep = {"inserted": 5, "skipped_existing": 1, "skipped_invalid": 0,
           "links_relinked": 2, "links_dropped": 1,
           "associations_inserted": 3, "associations_skipped": 0,
           "state_imported": True}
    out = M.render_report(rep)
    assert "5 memory(ies) inserted" in out
    assert "1 already present" in out
    assert "2 re-linked" in out
    assert "1 dropped" in out
    assert "derived state" in out
