"""Chunking primitives.

API-compatible reimplementation of the chunking functions from the
original ``journey_memory_writer`` module (sha256 / rough_token_count /
split_into_chunks), so existing callers keep working.

Design goals:
- Deterministic: same input, same chunks, on any machine.
- No tokenizer dependency: rough 4-chars/token estimate, which is all a
  chunking boundary needs (it is not a billing counter).
- No content loss: every non-whitespace character of the input appears in
  exactly one output chunk.
"""
from __future__ import annotations

import hashlib

# ~4 characters per token is a stable, conservative estimate for mixed
# English prose and JSON; chunk boundaries are advisory, not exact.
CHARS_PER_TOKEN = 4


def sha256(text: str) -> str:
    """Hex SHA-256 of the UTF-8 encoding of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rough_token_count(text: str) -> int:
    """Rough token estimate (~4 chars/token). Deterministic, dependency-free."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def _segments(text: str, max_chars: int):
    """Break text into pieces of at most ``max_chars`` at the coarsest
    boundary that fits: paragraph, then line, then hard slice."""
    for para in text.split("\n\n"):
        if len(para) <= max_chars:
            yield para
            continue
        for line in para.split("\n"):
            if len(line) <= max_chars:
                yield line
            else:
                for i in range(0, len(line), max_chars):
                    yield line[i : i + max_chars]


def split_into_chunks(text: str, max_tokens: int = 8192) -> list[str]:
    """Split ``text`` into chunks of at most ``max_tokens`` rough tokens.

    Chunks are packed greedily from paragraph/line boundaries so that no
    sentence is ever split unnecessarily. Whitespace *between* merged
    segments may be normalized (segments are joined without their original
    separators), but no non-whitespace character is ever dropped.
    """
    if not text:
        return []
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return [text]

    out: list[str] = []
    current = ""
    for seg in _segments(text, max_chars):
        if not seg:
            continue
        if not current:
            current = seg
        elif len(current) + len(seg) <= max_chars:
            current += seg
        else:
            out.append(current)
            current = seg
    if current:
        out.append(current)
    return out
