"""The judge protocol and the JSON handling every LLM judge shares."""

from __future__ import annotations

import json
import re
from typing import Protocol, runtime_checkable


@runtime_checkable
class Judge(Protocol):
    """Anything that can complete a system + user prompt."""

    model_id: str

    def complete(self, system: str, user: str, max_new_tokens: int = 256) -> str: ...


_OBJECT = re.compile(r"\{.*\}", re.S)
# an escaped backslash, an escaped quote, or a lone backslash
_ESC = re.compile(r'\\\\|\\"|\\')


def repair_backslashes(s: str) -> str:
    r"""Double every lone backslash so LaTeX such as ``\( \mathbf{A} \)`` becomes valid JSON."""
    return _ESC.sub(lambda m: m.group(0) if len(m.group(0)) == 2 else "\\\\", s)


def parse_json(raw: str) -> dict | None:
    m = _OBJECT.search(raw or "")
    if not m:
        return None
    for text in (m.group(0), repair_backslashes(m.group(0))):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        return obj if isinstance(obj, dict) else None
    return None


def ask_json(
    judge: Judge, system: str, user: str, retries: int = 1, max_new_tokens: int = 256
) -> dict | None:
    """Run the judge and parse a JSON object from its reply, retrying once with a stricter instruction."""
    for _ in range(retries + 1):
        out = parse_json(judge.complete(system, user, max_new_tokens=max_new_tokens))
        if out is not None:
            return out
        user += "\n\nReturn ONLY valid JSON, nothing else."
    return None


def yes(obj: dict | None, field: str = "verdict") -> bool:
    return bool(obj) and str(obj.get(field, "")).strip().lower().startswith("y")
