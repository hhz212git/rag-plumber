"""Every metric in the spec, computed from the ledgers.

Micro metrics pool claims across questions; macro metrics average per-question shares. Retrieval metrics use
the reference persona's gold claims; reader metrics are reported per persona.
"""

from __future__ import annotations

import math

import pandas as pd

from .ledger import ANSWER_LABELS, GOLD_LABELS


def _f(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def micro(series: pd.Series) -> float | None:
    s = series.dropna()
    return _f(s.astype(float).mean()) if len(s) else None


def macro(df: pd.DataFrame, col: str) -> float | None:
    """Mean over questions of the per-question mean of ``col`` (questions with no rows are skipped)."""
    if df.empty:
        return None
    return _f(df.groupby("qid")[col].mean().mean())


def retrieval_metrics(gold: pd.DataFrame, scores: dict[str, dict]) -> dict:
    ref = gold[gold["is_reference"]]
    probed = ref["in_corpus"].notna().all() and len(ref) > 0
    in_cand = ref[ref["in_candidates"]]
    rel = [
        sum(s["chunk_relevance"]) / len(s["chunk_relevance"]) for s in scores.values() if s["chunk_relevance"]
    ]
    return {
        "n_reference_claims": len(ref),
        "missing_content_upper_bound": micro(~ref["in_corpus"].astype(bool)) if probed else None,
        "probe_sensitivity": micro(in_cand["probe_found"]) if probed and len(in_cand) else None,
        "context_recall_at_k": micro(ref["in_candidates"]),
        "context_recall_final": micro(ref["in_final"]),
        "consolidation_loss": micro(ref["in_candidates"] & ~ref["in_final"]),
        "chunk_precision": _f(sum(rel) / len(rel)) if rel else None,
    }


def persona_metrics(
    gold: pd.DataFrame,
    answer_claims: pd.DataFrame,
    answers: pd.DataFrame,
    persona: str,
    sentence_range: tuple[int, int] | None = None,
) -> dict:
    g = gold[gold["persona"] == persona]
    ac = answer_claims[answer_claims["persona"] == persona]
    an = answers[answers["persona"] == persona]
    replied = an[~an["refused"]]
    out = {
        "n_questions": int(an["qid"].nunique()),
        "n_gold_claims": len(g),
        "claim_recall": macro(g.assign(a=g["answered"].astype(float)), "a"),
        "claim_precision": macro(ac.assign(c=ac["matches_reference"].astype(float)), "c"),
        "context_utilization": micro(g.loc[g["in_final"], "answered"]),
        "refusal_rate": micro(an["refused"]),
        "avg_sentences": _f(replied["n_sentences"].mean()) if len(replied) else None,
        "median_latency_s": _f(an["latency"].dropna().median()) if an["latency"].notna().any() else None,
    }
    for label in ANSWER_LABELS:
        out[f"{label}_rate"] = micro(ac["label"] == label) if len(ac) else None
    if sentence_range and len(replied):
        lo, hi = sentence_range
        out["length_compliance"] = micro(replied["n_sentences"].between(lo, hi))
    return out


def label_counts(gold: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {
        p: {label: int((g["label"] == label).sum()) for label in GOLD_LABELS}
        for p, g in gold.groupby("persona", sort=False)
    }


def summarize(
    gold: pd.DataFrame,
    answer_claims: pd.DataFrame,
    answers: pd.DataFrame,
    scores: dict[str, dict],
    sentence_range: dict[str, tuple[int, int]] | None = None,
) -> dict:
    sentence_range = sentence_range or {}
    personas = list(dict.fromkeys(answers["persona"]))
    return {
        "n_questions": len(scores),
        "retrieval": retrieval_metrics(gold, scores),
        "personas": {
            p: persona_metrics(gold, answer_claims, answers, p, sentence_range.get(p)) for p in personas
        },
        "labels": label_counts(gold),
    }
