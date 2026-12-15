"""A pipeline whose retrieval is scripted per question. Used by tests and the toy example to make every
stage label appear on purpose; the reader can still be a real LLM or the rule-based reader."""

from __future__ import annotations

from ..types import Chunk


class ScriptedPipeline:
    def __init__(
        self, chunks: list[Chunk], script: dict[str, tuple[list[str], list[str]]], reader, embedder=None
    ):
        """``script`` maps question text to (candidate chunk_ids in rank order, final chunk_ids in context order)."""
        self.by_id = {c.chunk_id: c for c in chunks}
        self.script = script
        self.reader = reader
        self.embedder = embedder

    def candidates(self, question: str, k: int) -> list[Chunk]:
        return [self.by_id[i] for i in self.script[question][0][:k]]

    def select(self, question: str, candidates: list[Chunk]) -> list[Chunk]:
        """The scripted final chunks that are still among the candidates. A candidate the script doesn't know (one the
        counterfactual test put in) is kept in front, and the list keeps the scripted size."""
        known_cands, final = self.script[question]
        ids = [c.chunk_id for c in candidates]
        new = [c for c in candidates if c.chunk_id not in known_cands]
        kept = [self.by_id[i] for i in final if i in ids]
        return (new + kept)[: len(final)]

    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str:
        return self.reader.answer(question, chunks, persona)
