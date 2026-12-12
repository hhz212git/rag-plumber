"""Judge-free retrieval check for datasets that label evidence passages (such as Qasper).

An evidence passage counts as retrieved when one chunk holds at least ``threshold`` of its content words. This
cross-checks the judge's context recall without any model call.
"""

from __future__ import annotations

from .text import overlap


def evidence_found(evidence: list[str], chunks: list[dict], threshold: float = 0.6) -> list[bool]:
    return [any(overlap(e, ch["text"]) >= threshold for ch in chunks) for e in evidence]


def evidence_recall(rows: dict[str, dict], dataset, threshold: float = 0.6) -> dict:
    cand, final = [], []
    for qid, row in rows.items():
        ev = dataset[qid].evidence
        if not ev:
            continue
        cand += evidence_found(ev, row["candidates"], threshold)
        final += evidence_found(ev, row["final"], threshold)
    if not cand:
        return {"n_evidence": 0, "evidence_recall_at_k": None, "evidence_recall_final": None}
    return {
        "n_evidence": len(cand),
        "evidence_recall_at_k": round(sum(cand) / len(cand), 4),
        "evidence_recall_final": round(sum(final) / len(final), 4),
    }
