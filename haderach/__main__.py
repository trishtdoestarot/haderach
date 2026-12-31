"""Haderach CLI.

Usage:
    python -m haderach verify [--session HERMES_SESSION_ID]
    python -m haderach state
    python -m haderach export [--out FILE] [--with-state] [--no-associations]
    python -m haderach import FILE

Credentials come from the environment (HADERACH_* or legacy POSTGRES_*).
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


def _export(db: Database, out: str | None, with_state: bool,
            with_associations: bool) -> int:
    from .migrate import export_payload

    with db.connection() as conn:
        payload = export_payload(
            conn, with_state=with_state, with_associations=with_associations
        )
    text = json.dumps(payload, indent=2, default=str)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"exported {payload['counts'].get('memories', 0)} memories -> {out}")
    else:
        print(text)
    return 0


def _import(db: Database, path: str) -> int:
    from .migrate import import_payload, render_report

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    with db.connection() as conn:
        # Destination store may be brand-new: self-migrate is idempotent.
        db.self_migrate(conn)
        report = import_payload(conn, payload)
    print(render_report(report))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="haderach",
        description="Haderach memory provider — integrity, state, and migration CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="verify hash-chain integrity of stored sessions")
    p_verify.add_argument("--session", default=None,
                          help="verify a single session by hermes_session_id")

    sub.add_parser("state", help="show memory state summary")

    p_export = sub.add_parser("export", help="export the portable memory payload (JSON)")
    p_export.add_argument("--out", default=None, help="write to FILE instead of stdout")
    p_export.add_argument("--with-state", action="store_true",
                          help="include derived state (pad_state, loom_state)")
    p_export.add_argument("--no-associations", action="store_true",
                          help="omit learned association pairs")

    p_import = sub.add_parser("import", help="import an export payload JSON file")
    p_import.add_argument("file", help="path to the export JSON")

    args = parser.parse_args()
    db = Database(Config.from_env())
    if args.cmd == "verify":
        return _verify(db, args.session)
    if args.cmd == "export":
        return _export(db, args.out, args.with_state, not args.no_associations)
    if args.cmd == "import":
        return _import(db, args.file)
    return _state(db)


if __name__ == "__main__":
    raise SystemExit(main())
