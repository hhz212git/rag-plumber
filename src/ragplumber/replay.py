"""Offline replay: re-pick the final chunks from saved candidates with a different selector.

No RAG LLM calls: answers are not regenerated, so replay reports retrieval-stage metrics only. Judge calls
are needed only for (claim, chunk) pairs the cache has not seen.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cache import Verdicts
from .config import SelectorCfg
from .io import append_jsonl, read_jsonl
from .selectors import select
from .types import Question, claim_id


def replay_run(
    run: dict[str, dict],
    dataset: dict[str, Question],
    key: dict,
    verdicts: Verdicts,
    selector: SelectorCfg,
    embedder,
    out_path: str | Path,
    log=print,
) -> dict[str, dict]:
    done = {r["qid"]: r for r in read_jsonl(out_path)}
    for qid, row in run.items():
        if qid in done or qid not in key:
            continue
        q = dataset[qid]
        final = select(q.question, row["candidates"], selector, embedder)
        claims = key[qid]["claims"].get(q.reference, [])
        out = {
            "qid": qid,
            "final": final,
            "cand_support": [verdicts.first_support(c, row["candidates"]) for c in claims],
            "final_support": [verdicts.first_support(c, final) for c in claims],
            "chunk_relevance": [
                verdicts.relevant(q.question, q.reference_answer, ch["text"]) for ch in final
            ],
        }
        append_jsonl(out_path, out)
        done[qid] = out
    log(f"replayed {len(done)} questions with {selector.label()} ({verdicts.stats()})")
    return done


def replay_frames(rows: dict[str, dict], dataset: dict[str, Question], key: dict) -> dict:
    """Ledger-shaped frames for ``compare``: reference-persona retrieval columns only."""
    recs = []
    for qid, r in rows.items():
        ref = dataset[qid].reference
        for i, claim in enumerate(key[qid]["claims"].get(ref, [])):
            recs.append(
                {
                    "qid": qid,
                    "persona": ref,
                    "is_reference": True,
                    "claim_id": claim_id(qid, ref, i),
                    "claim": claim,
                    "in_candidates": r["cand_support"][i] is not None,
                    "in_final": r["final_support"][i] is not None,
                }
            )
    return {"gold": pd.DataFrame(recs), "answer_claims": None, "scores": rows}
