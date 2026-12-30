"""Tests for hash-chain integrity (pure, no DB required)."""
from __future__ import annotations

from mnemosyne.chunking import sha256
from mnemosyne.integrity import verify_chain


def _make_chain(contents):
    """Build (seq, content, hash, prev_hash) rows as the provider would."""
    rows = []
    prev = None
    for i, c in enumerate(contents):
        h = sha256(c)
        rows.append((i, c, h, prev))
        prev = h
    return rows


def test_valid_chain_passes():
    rows = _make_chain(["first", "second", "third"])
    report = verify_chain(rows)
    assert report.ok
    assert report.checked == 3
    assert report.reason == "ok"


def test_tampered_content_detected():
    rows = _make_chain(["first", "second", "third"])
    rows[1] = (1, "SECOND-tampered", rows[1][2], rows[1][3])  # hash no longer matches
    report = verify_chain(rows)
    assert not report.ok
    assert report.first_bad_seq == 1
    assert "hash mismatch" in report.reason


def test_chain_break_detected():
    rows = _make_chain(["first", "second", "third"])
    rows[2] = (2, rows[2][1], rows[2][2], "0" * 64)  # wrong prev_hash
    report = verify_chain(rows)
    assert not report.ok
    assert report.first_bad_seq == 2
    assert "chain break" in report.reason


def test_first_row_must_have_null_prev():
    rows = _make_chain(["first"])
    rows[0] = (0, "first", sha256("first"), "abc123")
    report = verify_chain(rows)
    assert not report.ok
    assert report.first_bad_seq == 0


def test_single_row_chain():
    rows = _make_chain(["solo"])
    assert verify_chain(rows).ok


def test_empty_chain():
    report = verify_chain([])
    assert report.ok
    assert report.checked == 0
