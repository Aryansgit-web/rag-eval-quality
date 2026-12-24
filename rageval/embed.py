"""Embedding models (sentence-transformers) with an on-disk cache, plus a FAISS index."""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .cache import ArrayCache
from .config import stable_hash

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    max_seq_length: int | None

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model: str, device: str = "cpu", batch_size: int = 32,
                 query_prefix: str = "", doc_prefix: str = "", max_seq_length: int | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model, device=device)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.max_seq_length = self.model.max_seq_length
        self.batch_size = batch_size
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix

    @property
    def hf_tokenizer(self):
        return self.model.tokenizer

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        vecs = self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        )
        return vecs.astype("float32")


class HashingEmbedder:
    """Dependency-free bag-of-words embedder. Only for tests / smoke runs, not for results."""

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim
        self.max_seq_length = None

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        import re
        import zlib

        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class CachedEmbedder:
    """Caches embeddings per (model, text list). Re-runs load from .npy instantly."""

    def __init__(self, inner: Embedder, cache: ArrayCache):
        self.inner, self.cache = inner, cache
        self.name, self.max_seq_length = inner.name, inner.max_seq_length

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        key = stable_hash({"model": self.inner.name, "q": is_query,
                           "prefix": getattr(self.inner, "query_prefix" if is_query else "doc_prefix", ""),
                           "texts": texts})
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        vecs = self.inner.encode(texts, is_query)
        self.cache.set(key, vecs)
        return vecs


def build_embedder(cfg: dict, cache: ArrayCache) -> Embedder:
    e = cfg["embedding"]
    if e["model"].startswith("hashing"):
        inner: Embedder = HashingEmbedder()
    else:
        inner = SentenceTransformerEmbedder(
            e["model"], device=e.get("device", "cpu"), batch_size=e.get("batch_size", 32),
            query_prefix=e.get("query_prefix", ""), doc_prefix=e.get("doc_prefix", ""),
            max_seq_length=e.get("max_seq_length"),
        )
    return CachedEmbedder(inner, cache)


class VectorIndex:
    """Exact inner-product search (cosine, since vectors are normalised). Deterministic."""

    def __init__(self, vectors: np.ndarray):
        import faiss

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(np.ascontiguousarray(queries, dtype="float32"), k)
        return scores, ids
