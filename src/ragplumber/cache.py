"""SQLite verdict cache: every judge verdict is paid for once.

The key is a SHA-256 of the check type, judge model, prompt version and the texts involved, so a new judge
or a new prompt version never reuses stale verdicts.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .judges.checks import Checks


class VerdictCache:
    def __init__(self, path: str | Path | None):
        self.path = str(path) if path else ":memory:"
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("CREATE TABLE IF NOT EXISTS verdicts (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.db.commit()

    def get(self, key: str):
        row = self.db.execute("SELECT value FROM verdicts WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO verdicts VALUES (?, ?)", (key, json.dumps(value)))
        self.db.commit()

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]


class Verdicts:
    """Cached front end to a ``Checks`` implementation. Counts judge calls and cache hits."""

    def __init__(self, checks: Checks, cache: VerdictCache | None = None):
        self.checks = checks
        self.cache = cache if cache is not None else VerdictCache(None)  # an empty cache is falsy (len 0)
        self.calls = 0
        self.hits = 0

    def _key(self, kind: str, *texts: str) -> str:
        raw = json.dumps([kind, self.checks.model_id, self.checks.prompt_version, *texts])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cached(self, kind: str, texts: tuple[str, ...], compute, keep_none: bool = False):
        key = self._key(kind, *texts)
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit["v"]
        self.calls += 1
        value = compute()
        if value is not None or keep_none:
            self.cache.put(key, {"v": value})
        return value

    def supports(self, claim: str, text: str) -> bool:
        return bool(self._cached("supports", (claim, text), lambda: self.checks.supports(claim, text)))

    def relevant(self, question: str, reference: str, chunk: str) -> bool:
        return bool(
            self._cached(
                "relevant",
                (question, reference, chunk),
                lambda: self.checks.relevant(question, reference, chunk),
            )
        )

    def extract_claims(self, question: str, text: str) -> list[str] | None:
        # a failed extraction (None) is not cached, so a later run can retry it
        return self._cached("extract", (question, text), lambda: self.checks.extract_claims(question, text))

    def rewrite(self, kind: str, text: str, claim: str) -> str | None:
        return self._cached(f"rewrite_{kind}", (text, claim), lambda: self.checks.rewrite(kind, text, claim))

    def specificity(self, claim: str) -> int:
        return int(self._cached("specificity", (claim,), lambda: self.checks.specificity(claim)))

    def first_support(self, claim: str, chunks: list[dict]) -> int | None:
        """Index of the first chunk (in rank order) that supports the claim on its own; stops at the first yes."""
        for i, ch in enumerate(chunks):
            if self.supports(claim, ch["text"]):
                return i
        return None

    def stats(self) -> dict:
        return {"judge_calls": self.calls, "cache_hits": self.hits}
