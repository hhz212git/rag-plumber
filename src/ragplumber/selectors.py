"""Consolidators that pick the final chunks from the candidates. Shared by pipelines and offline replay."""

from __future__ import annotations

import numpy as np

from .config import SelectorCfg


def mmr(query: np.ndarray, docs: np.ndarray, k: int, lambda_mult: float = 0.5) -> list[int]:
    """Maximal marginal relevance over unit vectors. Returns indices into ``docs`` in pick order."""
    if len(docs) == 0:
        return []
    k = min(k, len(docs))
    rel = docs @ query
    picked = [int(np.argmax(rel))]
    while len(picked) < k:
        sim_to_picked = docs @ docs[picked].T  # (n, len(picked))
        score = lambda_mult * rel - (1 - lambda_mult) * sim_to_picked.max(axis=1)
        score[picked] = -np.inf
        picked.append(int(np.argmax(score)))
    return picked


def select(question: str, candidates: list, cfg: SelectorCfg, embedder=None) -> list:
    """Select final chunks from ``candidates`` (``Chunk`` objects or records) in rank order."""
    if cfg.type == "similarity":
        return list(candidates[: cfg.k])
    if embedder is None:
        raise ValueError("MMR needs an embedder")
    texts = [c.text if hasattr(c, "text") else c["text"] for c in candidates]
    q = embedder.embed([question])[0]
    idx = mmr(q, embedder.embed(texts), cfg.k, cfg.lambda_)
    return [candidates[i] for i in idx]
