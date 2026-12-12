"""Step 2, score: every judge verdict a question needs, saved raw so any metric can be recomputed for free."""

from __future__ import annotations

import time
from pathlib import Path

from .cache import Verdicts
from .io import append_jsonl, read_jsonl
from .pipelines.base import format_context
from .text import is_refusal, n_sentences
from .types import Question


def score_question(row: dict, q: Question, key_entry: dict, verdicts: Verdicts, refusal: str) -> dict:
    """Verdicts for one question.

    For every persona's gold claims: the index of the first candidate and the first final chunk that support it
    (``None`` if none does), and whether the answer covers it. For every answer claim: whether it matches the
    reference answer and whether the final chunks support it. For every final chunk: whether it is relevant.
    """
    context = format_context(row["final"])
    out: dict = {
        "qid": row["qid"],
        "chunk_relevance": [
            verdicts.relevant(q.question, q.reference_answer, ch["text"]) for ch in row["final"]
        ],
        "personas": {},
    }
    for persona, claims in key_entry["claims"].items():
        if persona not in row["answers"]:
            continue
        answer = row["answers"][persona]
        refused = is_refusal(answer, refusal)
        answer_claims = [] if refused else (verdicts.extract_claims(q.question, answer) or [])
        out["personas"][persona] = {
            "refused": refused,
            "n_sentences": n_sentences(answer),
            "gold": {
                "cand_support": [verdicts.first_support(c, row["candidates"]) for c in claims],
                "final_support": [verdicts.first_support(c, row["final"]) for c in claims],
                "answered": [verdicts.supports(c, answer) for c in claims],
            },
            "answer_claims": answer_claims,
            "correct": [verdicts.supports(c, q.reference_answer) for c in answer_claims],
            "supported": [verdicts.supports(c, context) for c in answer_claims],
        }
    return out


def score_run(
    run_path: str | Path,
    dataset: dict[str, Question],
    key: dict[str, dict],
    verdicts: Verdicts,
    scores_path: str | Path,
    refusal: str,
    log=print,
) -> dict[str, dict]:
    done = {r["qid"]: r for r in read_jsonl(scores_path)}
    for row in read_jsonl(run_path):
        qid = row["qid"]
        if qid in done:
            continue
        if qid not in key:
            log(f"q{qid}: not in the answer key, skipped")
            continue
        t0, calls0 = time.time(), verdicts.calls
        out = score_question(row, dataset[qid], key[qid], verdicts, refusal)
        out["secs"] = round(time.time() - t0, 2)
        append_jsonl(scores_path, out)
        done[qid] = out
        log(f"q{qid} scored ({verdicts.calls - calls0} judge calls, {out['secs']}s)")
    return done
