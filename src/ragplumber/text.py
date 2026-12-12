"""Text helpers: sentence splitting, content words, refusal detection."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "which",
        "who",
        "whom",
        "what",
        "when",
        "where",
        "why",
        "how",
        "than",
        "then",
        "so",
        "such",
        "not",
        "no",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "may",
        "might",
        "will",
        "shall",
        "into",
        "over",
        "under",
        "about",
        "after",
        "before",
        "between",
        "through",
        "during",
        "per",
        "via",
        "using",
        "used",
        "use",
        "also",
        "their",
        "there",
        "they",
        "them",
        "he",
        "she",
        "his",
        "her",
        "we",
        "our",
        "you",
        "your",
        "i",
    ]
)

_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|vs|etc|fig|eq|approx)\.", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def normalize(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if w not in STOPWORDS and (len(w) > 2 or w.isdigit())}


def split_sentences(text: str) -> list[str]:
    protected = _ABBREV.sub(lambda m: m.group(0).replace(".", "․"), text.strip())
    parts = [p.strip().replace("․", ".") for p in _SENT_SPLIT.split(protected)]
    return [p for p in parts if p and any(ch.isalnum() for ch in p)]


def n_sentences(text: str) -> int:
    return len(split_sentences(text))


def overlap(a: str, b: str) -> float:
    """Share of ``a``'s content words that also appear in ``b``."""
    wa = content_words(a)
    return len(wa & content_words(b)) / len(wa) if wa else 0.0


def is_refusal(answer: str, refusal: str) -> bool:
    """True only when the answer *opens* with the refusal sentence; a caveat inside an answer is not a refusal."""
    return normalize(answer).startswith(normalize(refusal)) if refusal else False
