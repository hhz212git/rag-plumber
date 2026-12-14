"""Report tables: the verified funnel, the failure table and the answer-claim 2x2. No model calls."""

from __future__ import annotations

import pandas as pd

from ..ledger import GOLD_LABELS, LOST_LABELS

# Barnett et al. (2024), "Seven Failure Points When Engineering a Retrieval Augmented Generation System"
FAILURE_POINTS = {
    "missing_from_corpus": "FP1 Missing content",
    "not_retrieved": "FP2 Missed the top-ranked documents",
    "dropped_at_consolidation": "FP3 Not in context (consolidation)",
    "retrieved_not_used": "FP4 Not extracted / FP7 Incomplete",
    "answered": "",
    "answered_from_model": "",
}

STAGE_NAMES = {
    "missing_from_corpus": "Missing from corpus",
    "not_retrieved": "Not retrieved",
    "dropped_at_consolidation": "Dropped at consolidation",
    "retrieved_not_used": "Retrieved, not used",
}


def funnel_table(gold: pd.DataFrame, counterfactual_summary: dict | None = None) -> pd.DataFrame:
    """One row per lost stage, over reference-persona gold claims: share lost, and the share the counterfactual
    test recovers (lost share x net recovery, with the net-recovery interval scaled the same way)."""
    ref = gold[gold["is_reference"]]
    n = len(ref)
    rows = []
    for stage in LOST_LABELS:
        lost = int((ref["label"] == stage).sum())
        share = lost / n if n else 0.0
        r = (counterfactual_summary or {}).get(stage)
        net = (r or {}).get("net_recovery") or {}
        diff = net.get("diff")
        rows.append(
            {
                "stage": stage,
                "name": STAGE_NAMES[stage],
                "failure_point": FAILURE_POINTS[stage],
                "claims_lost": lost,
                "share_lost": share,
                "counterfactual_n_questions": (r or {}).get("n_questions"),
                "net_recovery": diff,
                "share_recovered": share * max(diff, 0.0) if diff is not None else None,
                "recovered_lo": share * max(net["lo"], 0.0) if net.get("lo") is not None else None,
                "recovered_hi": share * max(net["hi"], 0.0) if net.get("hi") is not None else None,
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["n_claims"] = n
    return out


def failure_table(gold: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares per persona, label and cause. A claim with two causes counts once under each."""
    rows = []
    for persona, g in gold.groupby("persona", sort=False):
        total = len(g)
        for label in GOLD_LABELS:
            sub = g[g["label"] == label]
            if sub.empty:
                continue
            causes = (
                sub["causes"].fillna("") if "causes" in sub else pd.Series([""] * len(sub), index=sub.index)
            )
            split = [c for cs in causes for c in (cs.split(",") if cs else [""])]
            for cause, k in pd.Series(split).value_counts().items():
                rows.append(
                    {
                        "persona": persona,
                        "label": label,
                        "failure_point": FAILURE_POINTS[label],
                        "cause": cause or ("-" if label not in LOST_LABELS else "not run"),
                        "claims": int(k),
                        "share_of_persona_claims": round(int(k) / total, 4),
                    }
                )
    return pd.DataFrame(
        rows, columns=["persona", "label", "failure_point", "cause", "claims", "share_of_persona_claims"]
    )


def answer_2x2(answer_claims: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per persona: matches the reference (rows) x supported by the final chunks (columns), as claim counts."""
    out = {}
    for persona, a in answer_claims.groupby("persona", sort=False):
        t = pd.crosstab(
            a["matches_reference"].map({True: "matches reference", False: "not in reference"}),
            a["supported"].map({True: "supported by chunks", False: "not supported"}),
        )
        t = t.reindex(
            index=["matches reference", "not in reference"],
            columns=["supported by chunks", "not supported"],
            fill_value=0,
        )
        out[persona] = t
    return out


ANSWER_CELL_LABELS = {
    ("matches reference", "supported by chunks"): "grounded",
    ("matches reference", "not supported"): "self_knowledge",
    ("not in reference", "supported by chunks"): "noise",
    ("not in reference", "not supported"): "hallucination",
}
