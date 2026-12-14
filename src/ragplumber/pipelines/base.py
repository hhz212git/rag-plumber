"""The adapter protocols a pipeline implements, and the context format shared by every adapter."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..types import Chunk


@runtime_checkable
class Pipeline(Protocol):
    """A single-shot retrieve-then-read pipeline split into its three stages.

    Splitting ``candidates`` from ``select`` is what makes stage attribution and offline replay possible;
    ``answer`` taking an explicit chunk list is what makes the counterfactual test possible.
    """

    def candidates(self, question: str, k: int) -> list[Chunk]: ...

    def select(self, question: str, candidates: list[Chunk]) -> list[Chunk]: ...

    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str: ...


@runtime_checkable
class Store(Protocol):
    """Search over the whole corpus (used by the corpus probe and the near-miss and boundary-split causes)."""

    def search(self, text: str, k: int) -> list[Chunk]: ...

    def neighbours(self, chunk: Chunk) -> list[Chunk]: ...


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def format_context(chunks: list[Chunk] | list[dict]) -> str:
    """Give every chunk a header ("Source i | source") so the LLM can tell them apart."""
    parts = []
    for i, ch in enumerate(chunks, 1):
        text, source = (ch.text, ch.source) if isinstance(ch, Chunk) else (ch["text"], ch.get("source", ""))
        parts.append(f"[Source {i} | {source or '?'}]\n{text}")
    return "\n\n".join(parts)


def user_message(question: str, context: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}"
