"""Directory-plugin wrapper for the hermes-haderach memory provider.

Hermes' memory-provider resolver (``plugins/memory``) discovers a plugin
directory only if its root ``__init__.py`` mentions the provider contract:
the literal ``register_memory_provider`` / ``MemoryProvider`` in the first
8 KB, or an AST-visible ``register_memory_provider(...)`` call /
``MemoryProvider`` subclass in a top-level module. This repo is pip-layout
(code lives in the ``haderach/`` package, no root ``__init__.py``), so
without this wrapper ``find_provider_dir`` returns None for both names and
the configured provider warns *"configured but not installed"*.

This wrapper is the proven fix from Lilith's live install (trishmain,
2026-12-31), ported upstream so a reinstall can't lose it:

1. It inserts its own directory on ``sys.path`` so the sibling ``haderach``
   package is importable when Hermes loads the plugin directory as a
   standalone module.
2. It re-exports the package public API and defines ``register(ctx)`` —
   calling ``ctx.register_memory_provider(HaderachProvider())`` — in the
   plugin's top-level module, so both the text and AST heuristics pass.

Deployment fact this wrapper exists to document: the ``memory.provider``
config value must be the plugin DIRECTORY name (``hermes-haderach``), not
the internal provider name (``haderach``) — the resolver keys off
directory names.
"""
from __future__ import annotations

import os as _os
import sys as _sys

_pkg_dir = _os.path.dirname(_os.path.abspath(__file__))
if _pkg_dir not in _sys.path:
    _sys.path.insert(0, _pkg_dir)

from haderach import (  # noqa: F401
    HaderachProvider,
    Config,
    commit_gate,
    sha256,
    rough_token_count,
    split_into_chunks,
    verify_chain,
    ChainReport,
    load_soul,
    system_prompt_block,
    __version__,
)


def register(ctx) -> None:
    """Hermes plugin entrypoint: register the memory provider.

    Mirrors ``haderach.register``; defined here (rather than re-exported) so
    the resolver's AST heuristic sees the ``register_memory_provider`` call
    in the plugin's top-level module.
    """
    ctx.register_memory_provider(HaderachProvider())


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
    "register",
    "__version__",
]
