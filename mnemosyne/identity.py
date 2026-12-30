"""Identity layer: read the host profile's soul.md pointer at runtime.

Mnemosyne does NOT hardcode agent identity. Instead it follows the
layering model used by existing Hermes deployments:

    soul.md            = pointer  (identity constants, small, stable)
    PostgreSQL         = identity (durable continuity, hash-chained)
    Hermes memory      = infra cache
    LCM (lcm.db)       = transcript corpus

If the profile has a soul.md, its identity constants are injected into the
system prompt block; if not, a neutral block is emitted and the provider
still works fully.
"""
from __future__ import annotations

import os
from pathlib import Path


def find_profile_home() -> Path | None:
    """Locate the active Hermes profile home, if any."""
    for var in ("HERMES_HOME", "HERMES_PROFILE_HOME"):
        env = os.getenv(var)
        if env and Path(env).exists():
            return Path(env)
    candidates = [
        Path(os.path.expanduser("~")) / "AppData" / "Local" / "hermes",
        Path.home() / ".hermes",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _extract_identity_constants(text: str) -> str | None:
    """Pull the body of an '## Identity Constants' section, if present."""
    lines = text.splitlines()
    out: list[str] = []
    capturing = False
    for line in lines:
        if line.lstrip().startswith("#"):
            if capturing:
                break  # next heading ends the section
            low = line.lower()
            capturing = "identity" in low and "constant" in low
            continue
        if capturing:
            out.append(line)
    body = "\n".join(out).strip()
    return body or None


def load_soul(profile_home: str | os.PathLike | None = None) -> dict | None:
    """Load soul.md from the given (or discovered) profile home.

    Returns ``{"path", "text", "identity_constants"}`` or None.
    """
    base = Path(profile_home) if profile_home else find_profile_home()
    if base is None:
        return None
    path = base / "soul.md"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "path": str(path),
        "text": text,
        "identity_constants": _extract_identity_constants(text),
    }


def system_prompt_block(
    profile_home: str | os.PathLike | None = None,
    max_chars: int = 4000,
) -> str:
    """Build the provider's system-prompt injection.

    With a soul.md: identity constants + pointer instructions.
    Without: neutral description of the memory surface.
    """
    soul = load_soul(profile_home)
    if soul is None:
        return (
            "=== MEMORY (MNEMOSYNE) ===\n"
            "Durable memory lives in PostgreSQL: `memories` (provenance-gated facts),\n"
            "`sessions` + `chunks` (hash-chained transcripts), `affects` (optional life layer).\n"
            "Use mnemosyne_remember to persist, mnemosyne_recall to retrieve,\n"
            "mnemosyne_state to check integrity. Query memory rather than guessing from context."
        )
    constants = (soul["identity_constants"] or soul["text"]).strip()[:max_chars]
    return (
        "=== MEMORY (MNEMOSYNE) ===\n"
        "Identity record (pointer — the database is the continuity):\n"
        f"{constants}\n"
        "For anything not listed above, query the memory module:\n"
        "mnemosyne_recall / mnemosyne_state. Do not guess from context."
    )
