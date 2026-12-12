"""The judge checks every metric is built from.

``Checks`` is the interface the rest of the package uses. ``LLMChecks`` asks an LLM judge with versioned
prompt files; ``FakeChecks`` (in ``fake.py``) answers with deterministic rules for tests and dry runs.
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from string import Template
from typing import Protocol, runtime_checkable

from .base import Judge, ask_json, yes

REWRITES = ("paraphrase", "entity_swap", "number_swap", "negation", "tangent")

EXTRACT_SYS = "You extract atomic facts from text. Respond only with JSON."
EVAL_SYS = "You are a strict evaluator. Respond only with JSON."
REWRITE_SYS = "You rewrite text. Respond only with JSON."


@runtime_checkable
class Checks(Protocol):
    model_id: str
    prompt_version: str

    def extract_claims(self, question: str, text: str) -> list[str] | None: ...

    def supports(self, claim: str, text: str) -> bool: ...

    def relevant(self, question: str, reference: str, chunk: str) -> bool: ...

    def rewrite(self, kind: str, text: str, claim: str) -> str | None: ...

    def specificity(self, claim: str) -> int: ...


@cache
def load_prompt(version: str, name: str) -> Template:
    path = resources.files("ragplumber.judges") / "prompts" / version / f"{name}.txt"
    return Template(path.read_text(encoding="utf-8"))


class LLMChecks:
    """Checks answered by an LLM judge (local Qwen, Ollama, vLLM or any OpenAI-compatible API)."""

    def __init__(self, judge: Judge, prompt_version: str = "v1"):
        self.judge = judge
        self.model_id = judge.model_id
        self.prompt_version = prompt_version

    def _ask(self, system: str, name: str, max_new_tokens: int = 256, **fields: str) -> dict | None:
        user = load_prompt(self.prompt_version, name).safe_substitute(**fields)
        return ask_json(self.judge, system, user, max_new_tokens=max_new_tokens)

    def extract_claims(self, question: str, text: str) -> list[str] | None:
        out = self._ask(EXTRACT_SYS, "extract", max_new_tokens=512, question=question, text=text)
        claims = out.get("claims") if out else None
        if not isinstance(claims, list):
            return None
        return [str(c).strip() for c in claims if str(c).strip()]

    def supports(self, claim: str, text: str) -> bool:
        return yes(self._ask(EVAL_SYS, "supports", claim=claim, text=text))

    def relevant(self, question: str, reference: str, chunk: str) -> bool:
        return yes(self._ask(EVAL_SYS, "relevant", question=question, reference=reference, chunk=chunk))

    def rewrite(self, kind: str, text: str, claim: str) -> str | None:
        if kind not in REWRITES:
            raise ValueError(f"unknown rewrite {kind!r}")
        out = self._ask(REWRITE_SYS, f"rewrite_{kind}", max_new_tokens=400, text=text, claim=claim)
        value = out.get("text") if out else None
        return str(value) if value else None

    def specificity(self, claim: str) -> int:
        out = self._ask(EVAL_SYS, "specificity", max_new_tokens=32, claim=claim)
        try:
            return min(5, max(1, int(out["score"])))  # type: ignore[index]
        except (TypeError, KeyError, ValueError):
            return heuristic_specificity(claim)


def heuristic_specificity(claim: str) -> int:
    """Rule-based 1-5 specificity: counts numbers and proper or technical terms."""
    tokens = claim.replace(",", " ").split()
    score = 1
    for i, tok in enumerate(tokens):
        t = tok.strip(".;:()\"'")
        if not t:
            continue
        if (
            any(ch.isdigit() for ch in t)
            or (i > 0 and t[0].isupper())
            or any(ch in t for ch in "-_/")
            or (len(t) > 1 and t.isupper())
        ):
            score += 1
    return min(5, score)
