"""Directory-plugin wrapper for the hermes-haderach memory provider.

Hermes' directory-plugin loader treats a plugin directory as a package:
without a root ``__init__.py`` it never sees the directory as a memory
provider at all (the "configured but not installed" warning). This repo
is pip-layout — the importable package lives in ``haderach/`` — so this
wrapper re-exports the package's public API, most importantly
``register(ctx)``, the entrypoint the plugin loader calls.

With this file in place the repo installs as a directory plugin as-is
(``hermes -p <profile> plugins install <source>``) with no manual patching.

Note: the ``memory.provider`` config value must be the plugin/directory
name (``hermes-haderach``), not the internal provider name (``haderach``).
"""
from __future__ import annotations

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
    register,
    __version__,
)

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
