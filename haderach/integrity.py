"""Hash-chain integrity for stored transcript chunks.

Each chunk row carries ``hash = sha256(content)`` and ``prev_hash`` (the
previous chunk's hash; NULL for the first chunk of a session). A walk of the
chain therefore detects both tampered content and re-ordered/inserted rows.

``verify_chain`` is pure (operates on rows, no DB) so it is unit-testable
without Postgres.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from .chunking import sha256

Row = Tuple[int, Optional[str], Optional[str], Optional[str]]  # (seq, content, hash, prev_hash)


@dataclass
class ChainReport:
    ok: bool
    checked: int
    first_bad_seq: Optional[int]
    reason: str


def verify_chain(rows: Iterable[Row]) -> ChainReport:
    """Verify a hash chain. ``rows`` must be in ascending seq order.

    Checks, in order per row:
    1. ``hash`` matches sha256(content) when content is present.
    2. ``prev_hash`` links to the prior row's hash (first row: must be NULL).
    """
    prev: Optional[str] = None
    checked = 0
    for seq, content, h, prev_hash in rows:
        checked += 1
        if content is not None:
            expected = sha256(content)
            if h is None or expected != str(h).strip().lower():
                return ChainReport(
                    False,
                    checked,
                    seq,
                    f"hash mismatch at seq {seq} "
                    f"(stored {str(h)[:12] if h else None}..., computed {expected[:12]}...)",
                )
        stored_prev = prev_hash if prev_hash is not None else None
        if stored_prev != prev:
            return ChainReport(
                False,
                checked,
                seq,
                f"chain break at seq {seq}: prev_hash "
                f"{str(stored_prev)[:12] if stored_prev else None}... != prior hash "
                f"{str(prev)[:12] if prev else None}...",
            )
        prev = h
    return ChainReport(True, checked, None, "ok")


def verify_session(conn, hermes_session_id: str) -> ChainReport:
    """Verify the chunk chain for one session (by hermes_session_id)."""
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM sessions WHERE hermes_session_id = %s;",
        (hermes_session_id,),
    )
    row = cur.fetchone()
    if not row:
        return ChainReport(False, 0, None, f"session '{hermes_session_id}' not found")
    sid = row[0]
    cur.execute(
        "SELECT seq, content, hash, prev_hash FROM chunks WHERE session_id = %s ORDER BY seq ASC;",
        (sid,),
    )
    rows: List[Row] = cur.fetchall()
    return verify_chain(rows)


def verify_all(conn) -> dict:
    """Verify every session's chunk chain. Returns a summary dict."""
    cur = conn.cursor()
    cur.execute("SELECT id, hermes_session_id FROM sessions ORDER BY id;")
    sessions = cur.fetchall()

    total_chunks = 0
    ok_sessions = 0
    failures: list[dict] = []
    for sid, hermes_id in sessions:
        cur.execute(
            "SELECT seq, content, hash, prev_hash FROM chunks WHERE session_id = %s ORDER BY seq ASC;",
            (sid,),
        )
        rows: Sequence[Row] = cur.fetchall()
        total_chunks += len(rows)
        report = verify_chain(rows)
        if report.ok:
            ok_sessions += 1
        else:
            failures.append(
                {
                    "hermes_session_id": hermes_id,
                    "first_bad_seq": report.first_bad_seq,
                    "reason": report.reason,
                }
            )

    return {
        "sessions": len(sessions),
        "sessions_ok": ok_sessions,
        "sessions_failed": len(failures),
        "chunks": total_chunks,
        "failures": failures,
        "ok": not failures,
    }
