"""Step 1, generate: retrieve once per question, answer once per persona, save after every question."""

from __future__ import annotations

import time
from pathlib import Path

from .io import append_jsonl, read_jsonl
from .pipelines.base import Pipeline
from .types import Chunk, Question


def _records(chunks: list[Chunk]) -> list[dict]:
    return [{**c.to_record(), "rank": r} for r, c in enumerate(chunks)]


def generate_run(
    pipeline: Pipeline,
    dataset: dict[str, Question],
    run_path: str | Path,
    personas: list[str],
    candidates_k: int = 20,
    qids: list[str] | None = None,
    log=print,
) -> dict[str, dict]:
    """Write one row per question to ``run.jsonl``. Questions already in the file are skipped (resume-safe).

    Row: ``{"qid", "question", "candidates": [chunk + rank], "final": [chunk + rank], "answers": {persona: text},
    "latency": {persona: seconds}}``. Final chunks are guaranteed to be a subset of the candidates.
    """
    done = {r["qid"]: r for r in read_jsonl(run_path)}
    for qid in qids if qids is not None else list(dataset):
        qid = str(qid)
        if qid in done:
            continue
        q = dataset[qid]
        candidates = pipeline.candidates(q.question, candidates_k)
        final = pipeline.select(q.question, candidates)
        ids = {c.chunk_id for c in candidates}
        candidates = candidates + [c for c in final if c.chunk_id not in ids]  # keep the stages nested
        row = {
            "qid": qid,
            "question": q.question,
            "candidates": _records(candidates),
            "final": [
                {
                    **c.to_record(),
                    "rank": next(i for i, x in enumerate(candidates) if x.chunk_id == c.chunk_id),
                }
                for c in final
            ],
            "answers": {},
            "latency": {},
        }
        for persona in personas:
            t0 = time.time()
            row["answers"][persona] = pipeline.answer(q.question, final, persona)
            row["latency"][persona] = round(time.time() - t0, 3)
        append_jsonl(run_path, row)
        done[qid] = row
        log(f"question {qid} answered")
    return done
