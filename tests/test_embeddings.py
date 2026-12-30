"""Unit tests for mnemosyne.embeddings — pure logic + degradation paths.
No model download, no network: the real fastembed model is only exercised
in the live integration script, never in the test suite."""
import math
import sys
import types

import pytest

from mnemosyne.embeddings import (
    EmbeddingService,
    cosine_similarity,
    normalize,
    rank_by_cosine,
)


# ---------------------------------------------------------------- normalize
def test_normalize_produces_unit_vector():
    v = normalize([3.0, 4.0])
    assert math.isclose(sum(x * x for x in v), 1.0)


def test_normalize_zero_vector_passthrough():
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


# ------------------------------------------------------------ cosine
def test_cosine_identical_orthogonal_opposite():
    a = [1.0, 0.0]
    assert math.isclose(cosine_similarity(a, a), 1.0)
    assert cosine_similarity(a, [0.0, 1.0]) == 0.0
    assert math.isclose(cosine_similarity(a, [-1.0, 0.0]), -1.0)


def test_cosine_degenerate_inputs():
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], []) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0]) == 0.0  # dim mismatch


def test_cosine_zero_norm():
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


# ------------------------------------------------------------ rank_by_cosine
def test_rank_by_cosine_orders_and_tie_breaks():
    q = [1.0, 0.0]
    items = [
        ({"id": 5}, [1.0, 0.0]),   # sim 1.0
        ({"id": 2}, [0.0, 1.0]),   # sim 0.0, lower id
        ({"id": 9}, [0.0, 1.0]),   # sim 0.0, higher id
        ({"id": 3}, [1.0, 1.0]),   # sim ~0.707
    ]
    ranked = rank_by_cosine(q, items)
    ids = [doc["id"] for _, doc, _ in ranked]
    assert ids == [5, 3, 2, 9]  # exact, then ~0.7, then 0.0 ties by id asc


# ------------------------------------------------------------ service
def test_disabled_env_never_available():
    svc = EmbeddingService(enabled="false")
    assert svc.is_available() is False
    assert svc.embed(["anything"]) is None


def test_degrades_when_fastembed_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    svc = EmbeddingService()
    assert svc.is_available() is False
    assert svc.embed_one("text") is None


def test_degrades_when_module_lacks_text_embedding(monkeypatch):
    fake = types.ModuleType("fastembed")  # no TextEmbedding attribute
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    svc = EmbeddingService()
    assert svc.is_available() is False


def test_embed_normalizes_output(monkeypatch):
    class FakeModel:
        def embed(self, texts, batch_size=32):
            return [[3.0, 4.0] for _ in texts]

    svc = EmbeddingService()
    svc._model = FakeModel()
    svc._loaded = True
    out = svc.embed(["a", "b"])
    assert out is not None and len(out) == 2
    for v in out:
        assert math.isclose(sum(x * x for x in v), 1.0)


def test_embed_returns_none_on_model_error(monkeypatch):
    class BoomModel:
        def embed(self, texts, batch_size=32):
            raise RuntimeError("onnx exploded")

    svc = EmbeddingService()
    svc._model = BoomModel()
    svc._loaded = True
    assert svc.is_available() is True  # loaded OK; failure is per-call
    assert svc.embed(["a"]) is None


def test_as_pg_vector_format():
    assert EmbeddingService.as_pg_vector([1.0, 0.5, -2.0]) == "[1,0.5,-2]"
