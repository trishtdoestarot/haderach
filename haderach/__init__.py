"""Haderach — a PostgreSQL-backed memory provider for Hermes agents.

Named for the Kwisatz Haderach — the being of total, unbroken recall. Design principles:

- **No separate LLM.** Recall is deterministic: SQL + optional local
  vectors. Unlike Honcho, nothing here calls a deriver model.
- **Append-only integrity.** Transcript chunks are hash-chained (SHA-256);
  tampering and re-ordering are detectable by walking the chain.
- **Provenance at the write boundary.** A.L.I.A. v56 commit gate: every
  durable write declares source / status / scope / tier and receives an
  honest veracity score. Corruption happens at the write boundary, not the
  response boundary (arXiv:2607.10526).
- **LCM-aware.** Full transcripts are checkpointed *before* Hermes-LCM
  compresses the context window: lossless archive + lossy window.
- **Identity is a pointer, not code.** The host profile's ``soul.md`` is
  read at runtime; nothing agent-specific is hardcoded.

Layering model (respected, not invented here):

    soul.md            = pointer   (identity constants; small, stable)
    PostgreSQL         = identity  (durable continuity, hash-chained)
    Hermes memory      = infra cache
    LCM (lcm.db)       = transcript corpus (lossy, fast, session-scoped)
"""
from __future__ import annotations

from .chunking import rough_token_count, sha256, split_into_chunks
from .config import Config
from .gate import commit_gate
from .identity import load_soul, system_prompt_block
from .integrity import ChainReport, verify_chain
from .provider import HaderachProvider

# Single source of truth for the version: haderach/VERSION — read by
# pyproject.toml at build time ([tool.setuptools.dynamic]) and here at
# runtime, so there is exactly one place to bump.
#
# The deployed copy is where ``test_version`` cannot run, and a file-based
# share sync can drop the VERSION file (2026-12-31: live haderach/VERSION
# said 0.2.0 while plugin.yaml said 0.2.1). So the runtime read falls back
# to ``plugin.yaml`` (the plugin catalog) when the VERSION file is missing
# or empty, and never raises at import time — a missing file must not break
# a working deployment.
from pathlib import Path as _Path
import re as _re


def _load_version() -> str:
    vfile = _Path(__file__).with_name("VERSION")
    try:
        v = vfile.read_text(encoding="utf-8").strip()
        if v:
            return v
    except OSError:
        pass
    # Fallback: the plugin catalog (repo root, one level above haderach/).
    pfile = vfile.parent.parent / "plugin.yaml"
    try:
        m = _re.search(
            r"^\s*version:\s*(\S+)",
            pfile.read_text(encoding="utf-8"),
            flags=_re.MULTILINE,
        )
        if m:
            return m.group(1)
    except OSError:
        pass
    return "0.0.0"


__version__ = _load_version()

__all__ = [
    "HaderachProvider",
    "Config",
    "commit_gate",
    "sha256",
    "rough_token_count",
    "split_into_chunks",
    "verify_chain",
    "ChainReport",
    "load_soul",
    "system_prompt_block",
    "__version__",
]


def register(ctx) -> None:
    """Hermes plugin entrypoint: register the memory provider."""
    ctx.register_memory_provider(HaderachProvider())
