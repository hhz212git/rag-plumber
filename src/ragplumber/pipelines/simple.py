"""The built-in pipeline: in-memory store, a selector, and a reader (an LLM, or rules for tests)."""

from __future__ import annotations

from ..config import SelectorCfg
from ..selectors import select as run_selector
from ..text import content_words, split_sentences
from ..types import Chunk
from .base import format_context, user_message


class LLMReader:
    """Answers with any object exposing ``complete(system, user)`` and one system prompt per persona."""

    def __init__(self, llm, prompts: dict[str, str]):
        self.llm = llm
        self.prompts = prompts

    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str:
        return self.llm.complete(self.prompts[persona], user_message(question, format_context(chunks)))


class RuleReader:
    """A deterministic stand-in for an LLM, for tests and demos.

    It answers with every sentence of the context that shares at least ``min_shared`` content words with the
    question, up to the persona's sentence limit. ``attend`` limits how many chunks it reads, which imitates
    an LLM that ignores evidence lower in the context.
    """

    def __init__(
        self,
        max_sentences: dict[str, int] | None = None,
        refusal: str = "I don't know based on the available documents.",
        min_shared: int = 2,
        attend: int | None = None,
    ):
        self.max_sentences = max_sentences or {}
        self.refusal = refusal
        self.min_shared = min_shared
        self.attend = attend

    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str:
        q = content_words(question)
        picked: list[str] = []
        for ch in chunks[: self.attend] if self.attend else chunks:
            for s in split_sentences(ch.text):
                if len(content_words(s) & q) >= self.min_shared and s not in picked:
                    picked.append(s)
        limit = self.max_sentences.get(persona)
        picked = picked[:limit] if limit else picked
        return " ".join(picked) if picked else self.refusal


class SimplePipeline:
    def __init__(self, store, selector: SelectorCfg, reader, embedder=None):
        self.store = store
        self.selector = selector
        self.reader = reader
        self.embedder = embedder or getattr(store, "embedder", None)

    def candidates(self, question: str, k: int) -> list[Chunk]:
        return self.store.search(question, k)

    def select(self, question: str, candidates: list[Chunk]) -> list[Chunk]:
        return run_selector(question, candidates, self.selector, self.embedder)

    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str:
        return self.reader.answer(question, chunks, persona)
