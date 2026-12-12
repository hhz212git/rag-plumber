"""Datasets and the frozen answer key of gold claims."""

from __future__ import annotations

from pathlib import Path

from .cache import Verdicts
from .io import read_json, read_jsonl, write_json
from .types import Question


def load_dataset(path: str | Path) -> dict[str, Question]:
    """Load a JSONL dataset: one ``{"qid", "question", "gold": {persona: answer}, "reference"?, "evidence"?}`` per line."""
    out: dict[str, Question] = {}
    for row in read_jsonl(path):
        q = Question(
            qid=str(row["qid"]),
            question=row["question"],
            gold=dict(row["gold"]),
            reference=row.get("reference", ""),
            evidence=list(row.get("evidence", [])),
        )
        if q.qid in out:
            raise ValueError(f"duplicate qid {q.qid} in {path}")
        out[q.qid] = q
    if not out:
        raise ValueError(f"no questions in {path}")
    return out


def build_answer_key(
    dataset: dict[str, Question], verdicts: Verdicts, path: str | Path, log=print
) -> dict[str, dict]:
    """Extract gold claims once per persona and freeze them. Resume-safe: existing entries are kept.

    Each entry: ``{"question", "claims": {persona: [claim, ...]}, "flags": {persona: [flag, ...]}}``.
    A flag is free text for human review ("" = fine, "vague" = flagged by the judge report card).
    """
    key: dict[str, dict] = read_json(path, default={}) or {}
    failed = []
    for qid, q in dataset.items():
        entry = key.get(qid)
        if entry and all(entry["claims"].get(p) for p in q.personas):
            continue
        entry = entry or {"question": q.question, "claims": {}, "flags": {}}
        for persona, gold in q.gold.items():
            if entry["claims"].get(persona):
                continue
            claims = verdicts.extract_claims(q.question, gold)
            if not claims:
                failed.append((qid, persona))
                claims = []
            entry["claims"][persona] = claims
            entry["flags"][persona] = [""] * len(claims)
        key[qid] = entry
        write_json(path, key)
        log(f"q{qid}: " + ", ".join(f"{p} {len(c)}" for p, c in entry["claims"].items()) + " gold claims")
    if failed:
        log(f"claim extraction failed for {len(failed)} answers; rerun to retry: {failed[:10]}")
    return key


def load_answer_key(path: str | Path) -> dict[str, dict]:
    key = read_json(path)
    if key is None:
        raise FileNotFoundError(f"no answer key at {path}; run `ragplumber keys build` first")
    return key
