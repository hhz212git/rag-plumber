"""The claim ledger: one row per gold claim and per answer claim, with a verdict at each stage and one label."""

from __future__ import annotations

import pandas as pd

from .types import Question, claim_id

GOLD_LABELS = (
    "missing_from_corpus",
    "not_retrieved",
    "dropped_at_consolidation",
    "retrieved_not_used",
    "answered",
    "answered_from_model",
)
ANSWER_LABELS = ("grounded", "noise", "hallucination", "self_knowledge")
LOST_LABELS = GOLD_LABELS[:4]


def gold_label(in_corpus: bool | None, in_candidates: bool, in_final: bool, answered: bool) -> str:
    """Reduce the four stage verdicts to exactly one label (see the design doc's label table)."""
    if in_final:
        return "answered" if answered else "retrieved_not_used"
    if answered:
        return "answered_from_model"
    if in_candidates:
        return "dropped_at_consolidation"
    if in_corpus is False:
        return "missing_from_corpus"
    return "not_retrieved"  # in corpus, or not probed (see the in_corpus column)


def answer_label(matches_reference: bool, supported: bool) -> str:
    if matches_reference:
        return "grounded" if supported else "self_knowledge"
    return "noise" if supported else "hallucination"


def build_gold_ledger(
    dataset: dict[str, Question], key: dict, scores: dict[str, dict], coverage: dict | None = None
) -> pd.DataFrame:
    rows = []
    for qid, s in scores.items():
        q = dataset[qid]
        for persona, ps in s["personas"].items():
            g = ps["gold"]
            for i, claim in enumerate(key[qid]["claims"][persona]):
                probe = (coverage or {}).get(qid, {}).get(persona)
                probe_found = probe[i]["found"] if probe else None
                cand, final = g["cand_support"][i], g["final_support"][i]
                in_cand, in_final = cand is not None, final is not None
                # the probe can miss; a claim already found among the candidates is in the corpus
                in_corpus = True if in_cand else probe_found
                rows.append(
                    {
                        "qid": qid,
                        "persona": persona,
                        "is_reference": persona == q.reference,
                        "claim_id": claim_id(qid, persona, i),
                        "claim": claim,
                        "flag": (key[qid].get("flags", {}).get(persona) or [""] * (i + 1))[i],
                        "probe_found": probe_found,
                        "in_corpus": in_corpus,
                        "in_candidates": in_cand,
                        "in_final": in_final,
                        "answered": bool(g["answered"][i]),
                        "cand_rank": cand,
                        "final_pos": final,
                        "label": gold_label(in_corpus, in_cand, in_final, bool(g["answered"][i])),
                    }
                )
    df = pd.DataFrame(rows)
    for col in ("probe_found", "in_corpus"):
        if col in df:
            df[col] = df[col].astype("boolean")
    for col in ("cand_rank", "final_pos"):
        if col in df:
            df[col] = df[col].astype("Int64")
    return df


def build_answer_ledgers(scores: dict[str, dict], run: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (answer-claim ledger, one row per answer)."""
    claim_rows, answer_rows = [], []
    for qid, s in scores.items():
        for persona, ps in s["personas"].items():
            answer_rows.append(
                {
                    "qid": qid,
                    "persona": persona,
                    "refused": ps["refused"],
                    "n_sentences": ps["n_sentences"],
                    "n_claims": len(ps["answer_claims"]),
                    "latency": run.get(qid, {}).get("latency", {}).get(persona),
                }
            )
            for i, (c, ok, sup) in enumerate(
                zip(ps["answer_claims"], ps["correct"], ps["supported"], strict=True)
            ):
                claim_rows.append(
                    {
                        "qid": qid,
                        "persona": persona,
                        "claim_id": f"{qid}:{persona}:a{i}",
                        "claim": c,
                        "matches_reference": bool(ok),
                        "supported": bool(sup),
                        "label": answer_label(bool(ok), bool(sup)),
                    }
                )
    cols = ["qid", "persona", "claim_id", "claim", "matches_reference", "supported", "label"]
    return pd.DataFrame(claim_rows, columns=cols), pd.DataFrame(answer_rows)
