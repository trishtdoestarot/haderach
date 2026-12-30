"""Local embeddings for semantic recall (Phase 2).

fastembed (ONNX runtime, CPU) — no separate LLM, no per-query network
calls after first model load. The model cache lives at the standard
fastembed location (~/.cache/fastembed), which this deployment already
populates for the Hermes-LCM stack, so no download is needed when the
model matches.

Default model: nomic-ai/nomic-embed-text-v1.5 (768 dims).

Graceful degradation: if fastembed is not installed or the model is
unavailable, ``is_available()`` is False and recall falls back to
deterministic text search. Nothing else in the package depends on
embeddings being present.

Storage: vectors are stored in ``memories.embedding_json`` (JSONB —
portable, works on vanilla Postgres) and, when the pgvector extension
is available, mirrored into ``memories.embedding`` (vector, width =
``configured_dim()``; indexed search). JSONB is the canonical copy.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import List, Optional

DEFAULT_MODEL = "nomic-ai/nomic-embed-text-v1.5"
DEFAULT_DIM = 768
# Measured on nomic-embed-text-v1.5 with short factual statements:
# related query/memory pairs score >= ~0.51, unrelated pairs <= ~0.44.
# Tune via MNEMOSYNE_COSINE_FLOOR if your corpus behaves differently.
DEFAULT_COSINE_FLOOR = float(os.getenv("MNEMOSYNE_COSINE_FLOOR", "0.48"))

def configured_dim() -> int:
    """The embedding dimension this deployment uses — single source of
    truth shared by the embedder and the DDL (``db.self_migrate`` adds the
    pgvector column at this width, so the column always matches the model).
    Default 768 (nomic-embed-text-v1.5); override with ``MNEMOSYNE_EMBED_DIM``
    to match a different local model."""
    try:
        return max(1, int(os.getenv("MNEMOSYNE_EMBED_DIM", str(DEFAULT_DIM))))
    except (TypeError, ValueError):
        return DEFAULT_DIM

DEFAULT_CACHE_DIR = (
    os.getenv("MNEMOSYNE_EMBED_CACHE")
    or os.getenv("FASTEMBED_CACHE_PATH")
    or str(Path.home() / ".cache" / "fastembed")
)


def normalize(vector: List[float]) -> List[float]:
    """L2-normalize (cosine similarity == dot product after this).
    Zero vector passes through unchanged."""
    v = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0.0:
        return v
    return [x / norm for x in v]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity in [-1, 1]. 0.0 when either side is degenerate
    or dimensions mismatch (deterministic, no exception)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def rank_by_cosine(query_vec: List[float], items: List[tuple]) -> List[tuple]:
    """Rank (doc, embedding) items by cosine similarity to query_vec,
    descending; ties broken by item id ascending (deterministic).
    Returns (score, doc, embedding) tuples."""
    scored = [(cosine_similarity(query_vec, emb), doc, emb) for doc, emb in items]
    scored.sort(key=lambda t: (-t[0], t[1].get("id", 0)))
    return scored


class EmbeddingService:
    """Lazy, cache-backed local text embedder with graceful degradation."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        enabled: Optional[str] = None,
        dimension: Optional[int] = None,
    ):
        self.model_name = model_name or os.getenv("MNEMOSYNE_EMBED_MODEL", DEFAULT_MODEL)
        # "auto" (default) = use if available; "true" = require; "false" = never
        self.enabled = (enabled or os.getenv("MNEMOSYNE_EMBED", "auto")).strip().lower()
        self.dimension = dimension or configured_dim()
        self._model = None
        self._loaded = False
        self._load_failed = False

    def _load(self) -> None:
        if self._loaded:
            return
        import warnings

        warnings.filterwarnings("ignore", message=".*symlinks.*")
        from fastembed import TextEmbedding

        self._model = TextEmbedding(self.model_name, cache_dir=DEFAULT_CACHE_DIR)
        self._loaded = True

    def is_available(self) -> bool:
        """True when a local model can be (or was) loaded. Never raises."""
        if self.enabled == "false":
            return False
        if self._loaded:
            return self._model is not None
        if self._load_failed:
            return False
        try:
            self._load()
            return self._model is not None
        except Exception:
            self._load_failed = True
            return False

    def embed(self, texts: List[str]) -> Optional[List[List[float]]]:
        """Embed a batch; None when the local model is unavailable.
        Returned vectors are L2-normalized."""
        if not self.is_available():
            return None
        try:
            out = []
            for v in self._model.embed(list(texts), batch_size=32):
                out.append(normalize(list(map(float, v))))
            return out
        except Exception:
            return None

    def embed_one(self, text: str) -> Optional[List[float]]:
        batch = self.embed([text])
        return batch[0] if batch else None

    @staticmethod
    def as_pg_vector(vector: List[float]) -> str:
        """psycopg2 literal for a pgvector column: '[0.1,0.2,...]'"""
        return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"
