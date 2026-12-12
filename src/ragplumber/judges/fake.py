"""Deterministic, rule-based checks for tests, demos and dry runs. No model, no network."""

from __future__ import annotations

import re

from ..text import content_words, normalize, overlap, split_sentences
from .checks import REWRITES, heuristic_specificity

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class FakeChecks:
    """Claims are sentences; a text supports a claim when it contains all of the claim's content words."""

    model_id = "fake-rules"
    prompt_version = "fake-v1"

    def __init__(self) -> None:
        self.calls = 0

    def extract_claims(self, question: str, text: str) -> list[str] | None:
        self.calls += 1
        return split_sentences(text)

    def supports(self, claim: str, text: str) -> bool:
        self.calls += 1
        if normalize(claim) and normalize(claim) in normalize(text):
            return True
        need = content_words(claim)
        return bool(need) and need <= content_words(text)

    def relevant(self, question: str, reference: str, chunk: str) -> bool:
        self.calls += 1
        return (
            any(self.supports(s, chunk) for s in split_sentences(reference))
            or overlap(reference, chunk) >= 0.3
        )

    def rewrite(self, kind: str, text: str, claim: str) -> str | None:
        self.calls += 1
        if kind not in REWRITES:
            raise ValueError(f"unknown rewrite {kind!r}")
        if kind == "paraphrase":
            sents = split_sentences(text)
            return " ".join(reversed(sents)) if len(sents) > 1 else text
        if kind == "tangent":
            return "This topic is widely discussed in recent work, and practitioners hold a range of views on it."
        target = next((s for s in split_sentences(text) if overlap(claim, s) >= 0.5), text)
        if kind == "number_swap" and _NUMBER.search(target):
            changed = _NUMBER.sub(lambda m: str(int(float(m.group(0))) + 7), target, count=1)
        elif kind == "negation":
            changed = re.sub(r"\b(is|are|was|were|uses|use|can|does)\b", r"\1 not", target, count=1)
            changed = changed if changed != target else "It is not true that " + target
        else:  # entity swap, or a number swap on a claim with no number
            key = sorted(content_words(claim) & content_words(target), key=len, reverse=True)
            if not key:
                return "Zorblax " + target
            changed = re.sub(rf"\b{re.escape(key[0])}\b", "zorblax", target, count=1, flags=re.I)
        return text.replace(target, changed)

    def specificity(self, claim: str) -> int:
        self.calls += 1
        return heuristic_specificity(claim)
