"""Embedders: a dependency-free bag-of-words hasher, and sentence-transformers when installed."""

from __future__ import annotations

import hashlib

import numpy as np

from .text import content_words


class BowEmbedder:
    """Hashed bag of content words, L2-normalized. Good enough for tests and toy corpora; not for real use."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"bow-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in content_words(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)


class SentenceTransformerEmbedder:  # pragma: no cover - needs a model download
    def __init__(self, model: str = "multi-qa-mpnet-base-dot-v1"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError('install the embeddings extra: pip install "rag-plumber[embeddings]"') from e
        self.name = model
        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))


def build_embedder(name: str):
    if name == "bow" or name.startswith("bow-"):
        dim = int(name.split("-")[1]) if "-" in name else 1024
        return BowEmbedder(dim)
    return SentenceTransformerEmbedder(name)
