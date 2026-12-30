"""Tests for chunking: determinism, no content loss, boundary behavior."""
from __future__ import annotations

from mnemosyne.chunking import rough_token_count, sha256, split_into_chunks


def test_sha256_known_vector():
    assert sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_rough_token_count():
    assert rough_token_count("") == 0
    assert rough_token_count("a") == 1
    assert rough_token_count("x" * 400) == 100


def test_short_text_single_chunk():
    assert split_into_chunks("hello world") == ["hello world"]


def test_empty_text():
    assert split_into_chunks("") == []


def test_no_content_loss():
    text = ("The quick brown fox jumps over the lazy dog. " * 50) + (
        "Paragraph two with more words to push us past the boundary. " * 30
    ) + "\n\n" + ("Line break content: " + "token " * 400)
    chunks = split_into_chunks(text, max_tokens=64)
    stripped_input = "".join(text.split())
    stripped_chunks = "".join("".join(c.split()) for c in chunks)
    assert stripped_input == stripped_chunks


def test_deterministic():
    text = ("alpha " * 100) + "\n\n" + ("beta " * 200)
    a = split_into_chunks(text, max_tokens=100)
    b = split_into_chunks(text, max_tokens=100)
    assert a == b


def test_chunks_respect_max_tokens():
    text = "word " * 5000  # ~1000 tokens
    chunks = split_into_chunks(text, max_tokens=100)
    for c in chunks:
        assert rough_token_count(c) <= 100
