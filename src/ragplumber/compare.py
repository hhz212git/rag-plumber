"""Paired comparison of two runs (or a run and a replay) with bootstrap intervals on every difference."""

from __future__ import annotations

import pandas as pd

from .stats import PerQuestion, paired_bootstrap, per_question


def _chunk_precision(scores: dict[str, dict]) -> PerQuestion:
    rows = [
        {"qid": q, "rel": sum(s["chunk_relevance"]) / len(s["chunk_relevance"])}
        for q, s in scores.items()
        if s.get("chunk_relevance")
    ]
    return per_question(pd.DataFrame(rows), "rel", "macro") if rows else per_question(None, "rel")


def metric_table(frames: dict, personas: list[str] | None = None) -> dict[tuple[str, str], PerQuestion]:
    """Per-question forms of the headline metrics. ``frames`` holds ``gold``, ``answer_claims`` and ``scores``."""
    gold, ac, scores = frames["gold"], frames.get("answer_claims"), frames["scores"]
    ref = gold[gold["is_reference"]]
    out: dict[tuple[str, str], PerQuestion] = {
        ("retrieval", "context_recall_at_k"): per_question(ref, "in_candidates"),
        ("retrieval", "context_recall_final"): per_question(ref, "in_final"),
        ("retrieval", "consolidation_loss"): per_question(
            ref.assign(x=ref["in_candidates"] & ~ref["in_final"]), "x"
        ),
        ("retrieval", "chunk_precision"): _chunk_precision(scores),
    }
    if ac is None:
        return out
    for p in personas or sorted(gold["persona"].unique()):
        g, a = gold[gold["persona"] == p], ac[ac["persona"] == p]
        out[(p, "claim_recall")] = per_question(g, "answered", "macro")
        out[(p, "context_utilization")] = per_question(g[g["in_final"]], "answered")
        if len(a):
            out[(p, "claim_precision")] = per_question(a, "matches_reference", "macro")
            out[(p, "hallucination_rate")] = per_question(a.assign(x=a["label"] == "hallucination"), "x")
            out[(p, "noise_rate")] = per_question(a.assign(x=a["label"] == "noise"), "x")
    return out


def compare(frames_a: dict, frames_b: dict, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per metric: value in A, value in B, B - A with a 95% interval, and whether the change holds."""
    ta, tb = metric_table(frames_a), metric_table(frames_b)
    rows = []
    for key in ta:
        if key not in tb:
            continue
        r = paired_bootstrap(ta[key], tb[key], n_boot=n_boot, seed=seed)
        rows.append({"scope": key[0], "metric": key[1], **r})
    return pd.DataFrame(rows)


def format_table(df: pd.DataFrame, a: str = "A", b: str = "B") -> str:
    lines = [
        f"| scope | metric | {a} | {b} | change (95% CI) | verdict | n |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in df.itertuples():
        ci = (
            f"{r.diff:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})"
            if r.diff is not None and r.lo is not None
            else "n/a"
        )
        lines.append(
            f"| {r.scope} | {r.metric} | {_fmt(r.a)} | {_fmt(r.b)} | {ci} | {r.verdict} | {r.n_questions} |"
        )
    return "\n".join(lines)


def _fmt(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.3f}"
