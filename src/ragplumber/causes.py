"""Rule-based causes for each lost gold claim. Heuristics, cheap by design: most rules make no model calls.

| Label                    | Causes                                                           |
| ------------------------ | ---------------------------------------------------------------- |
| not_retrieved            | near_miss, vocabulary_gap, chunk_boundary_split                  |
| missing_from_corpus      | chunk_boundary_split (the fact is in the corpus, but split), absent |
| dropped_at_consolidation | redundancy_penalty, rank_cutoff                                  |
| retrieved_not_used       | mid_context, length_cap, distractors                             |

A claim can have several causes; a lost claim no rule explains is "unexplained".
"""

from __future__ import annotations

import pandas as pd

from .cache import Verdicts
from .config import CausesCfg
from .text import overlap
from .types import Question


def boundary_pair(claim: str, store, verdicts: Verdicts, k: int):
    """Two neighbouring chunks that support the claim only when joined, in document order, or None."""
    seen = set()
    for hit in store.search(claim, k):
        for nb in store.neighbours(hit):
            pair = tuple(sorted((hit.chunk_id, nb.chunk_id)))
            if pair in seen:
                continue
            seen.add(pair)
            first, second = (hit, nb) if hit.index < nb.index else (nb, hit)
            if verdicts.supports(claim, first.text + " " + second.text):
                return first, second
    return None


def _boundary_split(claim: str, store, verdicts: Verdicts, k: int) -> bool:
    return boundary_pair(claim, store, verdicts, k) is not None


def claim_causes(
    r: pd.Series,
    q: Question,
    row: dict,
    score: dict,
    coverage: dict | None,
    store,
    verdicts: Verdicts,
    cfg: CausesCfg,
    candidates_k: int,
    sentence_range: dict,
    probe_k: int = 20,
) -> list[str]:
    label, causes = r["label"], []
    final = row["final"]
    persona, i = r["persona"], int(r["claim_id"].rsplit(":", 1)[1])
    probe = ((coverage or {}).get(r["qid"], {}).get(persona) or [{}] * (i + 1))[i]
    if label == "not_retrieved":
        chunk = probe.get("chunk")
        if chunk and store is not None:
            deep = [c.chunk_id for c in store.search(q.question, candidates_k * cfg.near_miss_depth)]
            if chunk["chunk_id"] in deep and deep.index(chunk["chunk_id"]) >= candidates_k:
                causes.append("near_miss")
        if chunk and overlap(q.question, chunk["text"]) < cfg.vocab_gap:
            causes.append("vocabulary_gap")
        if store is not None and not chunk and _boundary_split(r["claim"], store, verdicts, probe_k):
            causes.append("chunk_boundary_split")
    elif label == "missing_from_corpus":
        split = store is not None and _boundary_split(r["claim"], store, verdicts, probe_k)
        causes.append("chunk_boundary_split" if split else "absent")
    elif label == "dropped_at_consolidation":
        cand = row["candidates"][int(r["cand_rank"])]
        if any(
            c["doc_id"] == cand["doc_id"] and abs(c.get("index", -9) - cand.get("index", -99)) == 1
            for c in final
        ):
            causes.append("redundancy_penalty")
        k = len(final)
        if k <= int(r["cand_rank"]) < k + cfg.rank_cutoff_window:
            causes.append("rank_cutoff")
    elif label == "retrieved_not_used":
        pos = int(r["final_pos"]) + 1
        lo, hi = cfg.mid_context
        if lo <= pos <= hi:
            causes.append("mid_context")
        rng = sentence_range.get(persona)
        ps = score["personas"].get(persona, {})
        if rng and ps.get("n_sentences", 0) >= rng[1]:
            causes.append("length_cap")
        rel = score.get("chunk_relevance") or []
        if rel and sum(rel) / len(rel) <= cfg.distractor_precision:
            causes.append("distractors")
    return causes or ["unexplained"]


def assign_causes(
    gold: pd.DataFrame,
    dataset: dict[str, Question],
    run: dict[str, dict],
    scores: dict[str, dict],
    coverage: dict | None,
    store,
    verdicts: Verdicts,
    cfg: CausesCfg,
    candidates_k: int,
    sentence_range: dict | None = None,
    probe_k: int = 20,
) -> pd.DataFrame:
    """Return the gold ledger with a ``causes`` column (comma-separated; empty for claims that were answered)."""
    out = gold.copy()
    causes = []
    for _, r in out.iterrows():
        if r["label"] in ("answered", "answered_from_model"):
            causes.append("")
            continue
        found = claim_causes(
            r,
            dataset[r["qid"]],
            run[r["qid"]],
            scores[r["qid"]],
            coverage,
            store,
            verdicts,
            cfg,
            candidates_k,
            sentence_range or {},
            probe_k,
        )
        causes.append(",".join(found))
    out["causes"] = causes
    return out


def cause_table(gold: pd.DataFrame) -> pd.DataFrame:
    """Counts of each (label, cause) pair over lost claims."""
    lost = gold[gold["causes"].fillna("") != ""]
    rows = [(r.persona, r.label, c) for r in lost.itertuples() for c in r.causes.split(",")]
    df = pd.DataFrame(rows, columns=["persona", "label", "cause"])
    return (
        df.value_counts()
        .rename("claims")
        .reset_index()
        .sort_values(["persona", "label", "claims"], ascending=[True, True, False])
    )
