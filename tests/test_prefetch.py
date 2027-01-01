"""Hermetic tests for the (c) prefetch pre-warm port (provider prefetch pair).

No DB, no network, no model:
  - render_prefetch: output contract (recall lines + open-conflict auto-pull)
  - _prefetch_key: stable md5-prefix cache key
  - prefetch: one-shot cache serve, then synchronous fallback
  - queue_prefetch: empty-query no-op; background thread populates the cache
    (threading faked to run synchronously; DB + recall faked)
"""
import pytest

from haderach import provider as P
from haderach.provider import HaderachProvider, render_prefetch


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def acquire(self):
        pass

    def release(self):
        pass


class FakeCur:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def cursor(self):
        return FakeCur()


class FakeCtx:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, *a):
        return False


class FakeDb:
    def connection(self):
        return FakeCtx(FakeConn())


class FakeEmbedder:
    def is_available(self):
        return False


class SyncThreading:
    """threading.Thread that runs the target inline on .start() — makes the
    background pre-warm deterministic in tests."""

    Lock = FakeLock

    class Thread:
        def __init__(self, target=None, daemon=None, **kw):
            self._target = target

        def start(self):
            if self._target:
                self._target()


@pytest.fixture(autouse=True)
def _quiet_stm_window(monkeypatch):
    """The STM window rides the prefetch rail (increment 2) as a subprocess
    of the profile's stm_window.py — env-dependent: HADERACH_STM_WINDOW is
    set in the gateway shell, so on this machine the real window renders and
    breaks the pre-rail None assertions (2027-01-01). These tests pin the
    PREFETCH contract, so unset the window env file-wide; the window layer
    gets its own tests below, which set it explicitly."""
    monkeypatch.delenv("HADERACH_STM_WINDOW", raising=False)


# ---------------------------------------------------------------------------
# render_prefetch — output contract
# ---------------------------------------------------------------------------

def test_render_memories_only():
    mems = [{"topic": "t1", "veracity": 90, "status": "FACT",
             "source": "USER", "content": "the deploy window is Tuesday"}]
    out = render_prefetch("deploy window", mems, [])
    assert out is not None
    assert "HADERACH RECALL for: deploy window" in out
    assert "t1 [v90 FACT/USER]" in out
    assert "the deploy window is Tuesday" in out
    assert "CONFLICTS" not in out


def test_render_conflicts_superseded_and_near_dup():
    conflicts = [
        {"type": "superseded", "old_id": 1, "new_id": 2, "new_topic": "newer"},
        {"type": "near_duplicate", "old_id": 3, "new_id": 4},
    ]
    out = render_prefetch("q", [], conflicts)
    assert "HADERACH OPEN CONFLICTS (resolve before relying on these):" in out
    assert "#1 superseded by #2 (newer)" in out
    assert "#3 / #4 near-duplicate — unadjudicated" in out
    assert "HADERACH RECALL" not in out


def test_render_empty_is_none():
    assert render_prefetch("q", [], []) is None


def test_render_truncates_long_content():
    mems = [{"topic": "t", "veracity": 50, "status": "LESSON", "source": "AGENT",
             "content": "x" * 500}]
    out = render_prefetch("q", mems, [])
    # 300-char content cap: the 500-char body must not survive whole.
    assert "x" * 300 in out
    assert "x" * 301 not in out


def test_render_truncates_long_query():
    out = render_prefetch("q" * 200, [{"topic": "t", "veracity": 1, "status": "FACT",
                                      "source": "USER", "content": "c"}], [])
    assert "HADERACH RECALL for: " + "q" * 80 in out
    assert "q" * 81 not in out


# ---------------------------------------------------------------------------
# _prefetch_key
# ---------------------------------------------------------------------------

def test_prefetch_key_stable_and_bounded():
    p = HaderachProvider()
    k1 = p._prefetch_key("the blue river")
    k2 = p._prefetch_key("the blue river")
    assert k1 == k2
    assert len(k1) == 8
    assert p._prefetch_key("other query") != k1


# ---------------------------------------------------------------------------
# prefetch — one-shot cache serve, then sync fallback
# ---------------------------------------------------------------------------

def test_prefetch_serves_cache_one_shot(monkeypatch):
    p = HaderachProvider()
    p._db = FakeDb()
    p._embedder = FakeEmbedder()
    mems = [{"topic": "cached", "veracity": 80, "status": "FACT",
             "source": "USER", "content": "from cache"}]
    p._prefetch_cache[p._prefetch_key("my query")] = {
        "timestamp": 0, "query": "my query", "memories": mems, "conflicts": []}

    calls = []
    monkeypatch.setattr("haderach.recall.recall_memories",
                        lambda *a, **k: calls.append(1) or [])

    out1 = p.prefetch("my query")
    assert "from cache" in out1
    assert calls == []  # served from cache — no DB round-trip
    # one-shot: entry consumed
    assert p._prefetch_key("my query") not in p._prefetch_cache
    # second call falls through to the sync path (empty DB result here)
    out2 = p.prefetch("my query")
    assert out2 is None and len(calls) == 1


# ---------------------------------------------------------------------------
# queue_prefetch — background thread populates the cache
# ---------------------------------------------------------------------------

def test_queue_prefetch_empty_query_noop(monkeypatch):
    started = []

    class RecThreading:
        Lock = FakeLock

        Lock = FakeLock

        class Thread:
            def __init__(self, target=None, daemon=None, **kw):
                started.append(kw)

            def start(self):
                pass

    monkeypatch.setattr("haderach.provider.threading", RecThreading())
    p = HaderachProvider()
    assert p.queue_prefetch("   ") is None
    assert p.queue_prefetch("") is None
    assert started == []  # no thread for blank queries
    assert p._prefetch_cache == {}


def test_queue_prefetch_background_populates_cache(monkeypatch):
    monkeypatch.setattr("haderach.provider.threading", SyncThreading)
    p = HaderachProvider()
    p._db = FakeDb()
    p._embedder = FakeEmbedder()
    mems = [{"topic": "bg", "veracity": 70, "status": "LESSON",
             "source": "AGENT", "content": "background recall result"}]
    conflicts = [{"type": "superseded", "old_id": 9, "new_id": 10,
                  "new_topic": "t"}]
    monkeypatch.setattr("haderach.recall.recall_memories",
                        lambda *a, **k: mems)
    monkeypatch.setattr("haderach.recall.conflict_report",
                        lambda *a, **k: conflicts)

    p.queue_prefetch("prewarm query")

    out = p.prefetch("prewarm query")
    assert "background recall result" in out
    assert "#9 superseded by #10 (t)" in out
    # served once, cache drained
    assert p._prefetch_cache == {}


def test_queue_prefetch_fail_open_on_db_error(monkeypatch):
    """A broken background recall must not crash or poison the cache — the
    later prefetch simply runs synchronously."""
    monkeypatch.setattr("haderach.provider.threading", SyncThreading)
    p = HaderachProvider()

    class Boom:
        def connection(self):
            raise RuntimeError("db down")

    p._db = Boom()
    p._embedder = FakeEmbedder()
    p.queue_prefetch("prewarm query")  # must not raise
    assert p._prefetch_cache == {}
    assert p.prefetch("prewarm query") is None  # sync path also failed open


# ---------------------------------------------------------------------------
# _stm_window_section — the STM window rail (increment 2, 2026-12-31).
# The window rode the prefetch rail untested until 2027-01-01; these pin
# its own contract: env-gated, fail-open, and the composition rules on the
# rail (cache hit -> recall + window; empty recall -> window only).
# ---------------------------------------------------------------------------

def _write_window_script(tmp_path, body):
    script = tmp_path / "stm_window_test.py"
    script.write_text(body, encoding="utf-8")
    return str(script)


def test_stm_window_unset_env_skips(monkeypatch):
    monkeypatch.delenv("HADERACH_STM_WINDOW", raising=False)
    p = HaderachProvider()
    assert p._stm_window_section("s1") == ""


def test_stm_window_stm_false_disables(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "HADERACH_STM_WINDOW",
        _write_window_script(tmp_path, "print('[STM WINDOW] hello')"),
    )
    p = HaderachProvider()
    assert p._stm_window_section("s1") == "[STM WINDOW] hello"
    monkeypatch.setenv("HADERACH_STM", "false")
    assert p._stm_window_section("s1") == ""  # disable wins over the path


def test_stm_window_missing_script_fail_open(monkeypatch, tmp_path):
    monkeypatch.setenv("HADERACH_STM_WINDOW", str(tmp_path / "nope.py"))
    p = HaderachProvider()
    assert p._stm_window_section("s1") == ""


def test_stm_window_broken_script_fail_open(monkeypatch, tmp_path):
    # Non-zero exit: the window never blocks the recall.
    monkeypatch.setenv(
        "HADERACH_STM_WINDOW",
        _write_window_script(tmp_path, "import sys; sys.exit(3)"),
    )
    p = HaderachProvider()
    assert p._stm_window_section("s1") == ""


def test_stm_window_rides_cache_hit(monkeypatch):
    """Composition: cache hit -> recall block + window, window last."""
    p = HaderachProvider()
    p._prefetch_cache[p._prefetch_key("q")] = {
        "timestamp": 0, "query": "q",
        "memories": [{"topic": "t", "content": "c", "veracity": 90,
                      "status": "FACT", "source": "TRICIA"}],
        "conflicts": [],
    }
    monkeypatch.setattr(p, "_stm_window_section", lambda sid: "[STM WINDOW] w")
    out = p.prefetch("q")
    assert "HADERACH RECALL for: q" in out
    assert out.endswith("\n\n[STM WINDOW] w")


def test_stm_window_empty_recall_returns_window_only(monkeypatch):
    """Composition: empty recall + window -> the window alone (not None)."""
    p = HaderachProvider()
    monkeypatch.setattr(p, "_prefetch_fetch", lambda q: ([], []))
    monkeypatch.setattr(p, "_stm_window_section", lambda sid: "[STM WINDOW] w")
    assert p.prefetch("q") == "[STM WINDOW] w"


def test_stm_window_char_cap_keeps_head_and_tail(monkeypatch, tmp_path):
    """Kira review #3: uncapped, a growing live stream bloats every turn's
    context. Over the cap, output is truncated keeping head + tail (the
    anchor header and the most recent drops are the parts that carry)."""
    import haderach.provider as PV

    body = (
        "head_marker = 'H' * 100\n"
        "mid = 'm' * 20000\n"
        "tail_marker = 'T' * 100\n"
        "print(head_marker + mid + tail_marker)\n"
    )
    monkeypatch.setenv("HADERACH_STM_WINDOW", _write_window_script(tmp_path, body))
    monkeypatch.setattr(PV, "STM_WINDOW_CHAR_CAP", 1000)  # small cap, fast test
    p = HaderachProvider()
    out = p._stm_window_section("s1")
    assert len(out) <= 1000 + len("\n…[STM window truncated — head and tail kept]…\n")
    assert out.startswith("H")  # head (anchor side) preserved
    assert out.rstrip().endswith("T")  # tail (most recent) preserved
    assert "truncated" in out
