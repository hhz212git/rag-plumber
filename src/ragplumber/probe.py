"""Corpus probe: is each gold claim anywhere in the corpus?

The probe searches the whole store with the claim text and asks the judge about the top ``k`` hits one at a
time, stopping at the first yes. A miss is an *upper bound* on missing content (the probe can miss a claim
that is there), so its sensitivity is reported beside it.
"""

from __future__ import annotations

from pathlib import Path

from .cache import Verdicts
from .io import read_json, write_json


def probe_claim(claim: str, store, verdicts: Verdicts, k: int) -> dict:
    for rank, ch in enumerate(store.search(claim, k)):
        if verdicts.supports(claim, ch.text):
            return {"found": True, "rank": rank, "chunk": ch.to_record()}
    return {"found": False, "rank": None, "chunk": None}


def probe_key(key: dict[str, dict], store, verdicts: Verdicts, k: int, path: str | Path, log=print) -> dict:
    """Probe every gold claim of every persona. Resume-safe; writes ``{qid: {persona: [probe result]}}``."""
    coverage = read_json(path, default={}) or {}
    for qid, entry in key.items():
        if qid in coverage:
            continue
        coverage[qid] = {
            p: [probe_claim(c, store, verdicts, k) for c in claims] for p, claims in entry["claims"].items()
        }
        write_json(path, coverage)
        found = [r["found"] for rs in coverage[qid].values() for r in rs]
        log(f"q{qid}: {sum(found)}/{len(found)} gold claims found in corpus")
    return coverage
