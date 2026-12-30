"""Mnemosyne CLI.

Usage:
    python -m mnemosyne verify [--session HERMES_SESSION_ID]
    python -m mnemosyne state

Credentials come from the environment (MNEMOSYNE_* or legacy POSTGRES_*).
"""
from __future__ import annotations

import argparse
import json

from .config import Config
from .db import Database


def _verify(db: Database, session: str | None) -> int:
    from .integrity import verify_all, verify_session

    with db.connection() as conn:
        if session:
            report = verify_session(conn, session)
            print(f"session {session}: {'OK' if report.ok else 'BROKEN'} "
                  f"({report.checked} chunks checked)")
            if not report.ok:
                print(f"  first failure at seq {report.first_bad_seq}: {report.reason}")
            return 0 if report.ok else 1
        summary = verify_all(conn)
        print(json.dumps(summary, indent=2, default=str))
        return 0 if summary["ok"] else 1


def _state(db: Database) -> int:
    from .recall import state_summary

    with db.connection() as conn:
        summary = state_summary(conn)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="mnemosyne",
        description="Mnemosyne memory provider — integrity and state CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="verify hash-chain integrity of stored sessions")
    p_verify.add_argument("--session", default=None,
                          help="verify a single session by hermes_session_id")

    sub.add_parser("state", help="show memory state summary")

    args = parser.parse_args()
    db = Database(Config.from_env())
    if args.cmd == "verify":
        return _verify(db, args.session)
    return _state(db)


if __name__ == "__main__":
    raise SystemExit(main())
