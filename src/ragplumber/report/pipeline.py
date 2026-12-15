"""Data for the report's pipeline diagram: where each gold claim was lost, laid out on the RAG system of
Barnett et al. (2024), "Seven Failure Points When Engineering a Retrieval Augmented Generation System", Figure 1.

No model calls: everything comes from the gold ledger, the run records and the run's config."""

from __future__ import annotations

import pandas as pd

from ..counterfactual import counterfactual_ledger, counterfactual_summary
from ..ledger import LOST_LABELS

MIN_QUESTIONS = 5  # fewer tested questions than this and the diagram won't call a stage confirmed or not

FAILURE_POINTS = {
    "missing_from_corpus": {
        "name": "Missing content",
        "code": "FP1",
        "definition": "The fact is not in any chunk of the corpus, so no retriever could find it.",
    },
    "not_retrieved": {
        "name": "Missed top ranked",
        "code": "FP2",
        "definition": "The fact is in the corpus, but not among the {candidates_k} candidates the retriever returned.",
    },
    "dropped_at_consolidation": {
        "name": "Not in context",
        "code": "FP3",
        "definition": "The fact was among the candidates, but the consolidator left it out of the chunks sent "
        "to the reader.",
    },
    "retrieved_not_used": {
        "name": "Not extracted / incomplete",
        "code": "FP4, FP7",
        "definition": "The fact was in the reader's context, but the answer leaves it out.",
    },
}

FROM_MODEL = {
    "name": "From model knowledge",
    "code": "",
    "definition": "These facts are in the answer, but none of the final chunks supports them: the reader "
    "supplied them itself. They count as answered, not lost.",
}

CAUSE_NAMES = {
    "near_miss": "near miss",
    "vocabulary_gap": "vocabulary gap",
    "chunk_boundary_split": "split across chunks",
    "absent": "absent from corpus",
    "redundancy_penalty": "redundancy penalty",
    "rank_cutoff": "rank cutoff",
    "mid_context": "mid-context",
    "length_cap": "length cap",
    "distractors": "distractors",
    "unexplained": "unexplained",
}


def _short(text: str, n: int = 21) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def stage_captions(config: dict | None) -> dict[str, str]:
    """One short line per stage from the run's config, e.g. '1000 chars, 150 overlap'. Missing keys give ''."""
    cfg = config or {}
    pipe = cfg.get("pipeline") or {}
    chunking = (cfg.get("corpus") or {}).get("chunking") or {}
    sel = pipe.get("selector") or {}
    out = {
        "chunker": "",
        "retriever": "",
        "candidates": "Candidates",
        "consolidator": "",
        "final": "In context",
    }
    if chunking.get("size"):
        out["chunker"] = f"{chunking['size']} chars, {chunking.get('overlap', 0)} overlap"
    if pipe.get("embedding"):
        out["retriever"] = _short(str(pipe["embedding"]))
    if pipe.get("candidates_k"):
        out["candidates"] = f"Top {pipe['candidates_k']} chunks"
    if sel.get("type"):
        kind = "MMR, λ " + f"{sel.get('lambda_', 0.5):g}" if sel["type"] == "mmr" else str(sel["type"])
        out["consolidator"] = f"{kind}, top {sel['k']}" if sel.get("k") else kind
    if sel.get("k"):
        out["final"] = f"Top {sel['k']} in context"
    out["reader"] = _short(str((pipe.get("llm") or {}).get("model", "")))
    return out


def _views(gold: pd.DataFrame) -> list[dict]:
    """Which gold answers the diagram can show. If every reference answer comes from one persona, that persona
    is the default view; otherwise 'Reference answers' is."""
    personas = list(dict.fromkeys(gold["persona"]))
    ref_personas = set(gold.loc[gold["is_reference"], "persona"])
    views = []
    if len(ref_personas) == 1:
        (ref,) = ref_personas
        for p in personas:
            views.append(
                {"id": f"p:{p}", "label": f"{p.capitalize()} (reference)" if p == ref else p.capitalize()}
            )
        views.sort(key=lambda v: v["id"] != f"p:{ref}")
    else:
        views.append({"id": "reference", "label": "Reference answers"})
        views += [{"id": f"p:{p}", "label": p.capitalize()} for p in personas]
    return views


def _in_view(gold: pd.DataFrame, view: str) -> pd.Series:
    return gold["is_reference"] if view == "reference" else gold["persona"] == view[2:]


def counts(gold: pd.DataFrame, view: str) -> dict:
    g = gold[_in_view(gold, view)]
    c = {
        label: int((g["label"] == label).sum()) for label in (*LOST_LABELS, "answered", "answered_from_model")
    }
    c["total"] = len(g)
    c["in_answer"] = c["answered"] + c["answered_from_model"]
    c["lost"] = sum(c[label] for label in LOST_LABELS)
    return c


def _outcomes(rows: list[dict]) -> dict[tuple, dict]:
    """Per lost claim, whether each counterfactual test arm's answer covered it, and where the claim was lost again
    when the counterfactual answer still missed it."""
    out: dict[tuple, dict] = {}
    led = counterfactual_ledger(rows)
    for r in led[led["kind"] == "target"].itertuples():
        o = out.setdefault((str(r.qid), r.persona, r.claim_id), {})
        o[r.arm] = bool(r.covered)
        if r.arm == "counterfactual":
            o["lost_at"] = r.lost_at if isinstance(r.lost_at, str) else None
    return out


def _verdict(stats: dict) -> str:
    net = stats.get("net_recovery")
    if stats["n_questions"] < MIN_QUESTIONS:
        return "too_few"
    if not net or net.get("lo") is None:
        return "no_control"
    return "confirmed" if net["lo"] > 0 else "not_confirmed"


def _stage_results(gold: pd.DataFrame, rows: list[dict], view: str, seed: int) -> dict:
    """Counterfactual test results per stage for one view: questions tested, net recovery, the claim recall
    ceiling if the stage were fixed, and a verdict."""
    if not rows:
        return {}
    g = gold[_in_view(gold, view)]
    keep = set(zip(g["qid"].astype(str), g["persona"], strict=True))
    ledger = counterfactual_ledger(rows)
    ledger = ledger[[(str(q), p) in keep for q, p in zip(ledger["qid"], ledger["persona"], strict=True)]]
    if ledger.empty:
        return {}
    out = {}
    for stage, st in counterfactual_summary(ledger, g, seed=seed).items():
        ceiling = (st.get("recoverable_claim_recall") or {}).get("value")
        out[stage] = {
            "questions": st["n_questions"],
            "net": (st.get("net_recovery") or {}).get("diff"),
            "now": st.get("claim_recall_micro_now"),
            "ceiling": ceiling,
            "verdict": _verdict(st),
        }
    return out


def pipeline_view(
    gold: pd.DataFrame,
    questions: dict[str, str],
    config: dict | None,
    counterfactual_rows: list[dict] | None = None,
) -> dict:
    """Everything the diagram needs, JSON-serialisable: views, per-view counts, the lost or model-supplied
    claims with their causes and counterfactual test outcomes, and per-stage counterfactual results."""
    captions = stage_captions(config)
    k = ((config or {}).get("pipeline") or {}).get("candidates_k")
    seed = ((config or {}).get("counterfactual") or (config or {}).get("repair") or {}).get("seed", 0)
    fps = {
        label: {**fp, "definition": fp["definition"].format(candidates_k=f"top {k}" if k else "top")}
        for label, fp in FAILURE_POINTS.items()
    }
    fps["answered_from_model"] = FROM_MODEL
    views = _views(gold)
    rows = counterfactual_rows or []
    outcomes = _outcomes(rows)
    shown = gold[gold["label"].isin([*LOST_LABELS, "answered_from_model"])]
    claims = []
    for r in shown.itertuples():
        arms = outcomes.get((str(r.qid), r.persona, getattr(r, "claim_id", None)))
        claims.append(
            {
                "qid": str(r.qid),
                "persona": r.persona,
                "ref": bool(r.is_reference),
                "claim": r.claim,
                "label": r.label,
                "causes": [
                    CAUSE_NAMES.get(c, c.replace("_", " "))
                    for c in (getattr(r, "causes", "") or "").split(",")
                    if c
                ],
                "cf": None
                if not arms or "counterfactual" not in arms
                else {
                    "with": arms["counterfactual"],
                    "rerun": arms.get("rerun"),
                    "placebo": arms.get("placebo"),
                    "lost_at": arms.get("lost_at"),
                },
            }
        )
    used = {c["qid"] for c in claims}
    return {
        "views": views,
        "default": views[0]["id"],
        "counts": {v["id"]: counts(gold, v["id"]) for v in views},
        "n_questions": int(gold["qid"].nunique()),
        "failure_points": fps,
        "captions": captions,
        "claims": claims,
        "questions": {str(q): t for q, t in questions.items() if str(q) in used},
        "counterfactual": {v["id"]: _stage_results(gold, rows, v["id"], seed) for v in views},
        "min_questions": MIN_QUESTIONS,
        "synthetic_chunks": bool(((config or {}).get("counterfactual") or {}).get("synthetic_chunks")),
    }
