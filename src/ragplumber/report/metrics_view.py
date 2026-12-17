"""Data for the report's metrics section: the headline metrics per persona with 95% intervals, the retrieval metrics,
and what each persona's answer claims are made of."""

from __future__ import annotations

import pandas as pd

from ..compare import metric_table
from ..ledger import ANSWER_LABELS
from ..stats import bootstrap_ci, per_question

# (group title, [(metric key, label, which way is better, what it measures)])
GROUPS = [
    (
        "Did the answer get the facts?",
        [
            (
                "claim_recall",
                "Claim recall",
                "higher",
                "Share of gold claims the answer covers, averaged over questions.",
            ),
            (
                "context_utilization",
                "Context utilization",
                "higher",
                "Of the gold claims whose evidence reached the reader's context, the share the answer used.",
            ),
        ],
    ),
    (
        "Can you trust what it says?",
        [
            (
                "claim_precision",
                "Claim precision",
                "higher",
                "Share of the answer's claims that match the reference answer, averaged over questions.",
            ),
            (
                "hallucination_rate",
                "Hallucination rate",
                "lower",
                "Share of the answer's claims found in neither the reference answer nor the context.",
            ),
        ],
    ),
    (
        "Did it follow the brief?",
        [
            (
                "length_compliance",
                "Length compliance",
                "higher",
                "Share of answers (refusals aside) within the persona's sentence range.",
            ),
            ("refusal_rate", "Refusal rate", "lower", "Share of questions the reader declined to answer."),
        ],
    ),
]

COMPOSITION = {
    "grounded": "matches the reference, from the context",
    "self_knowledge": "matches it, from model knowledge",
    "noise": "not in the reference, from the context",
    "hallucination": "in neither (hallucination)",
}
ORDER = ("grounded", "self_knowledge", "noise", "hallucination")
assert set(ORDER) == set(ANSWER_LABELS)


def _per_question(led: dict, persona: str, key: str, sentence_range: dict) -> object | None:
    """Per-question form of a persona metric that metric_table doesn't cover."""
    an = led["answers"]
    an = an[an["persona"] == persona]
    if key == "refusal_rate":
        return per_question(an.assign(x=an["refused"]), "x")
    if key == "length_compliance":
        rng = sentence_range.get(persona)
        replied = an[~an["refused"]]
        if not rng or not len(replied):
            return None
        return per_question(replied.assign(x=replied["n_sentences"].between(*rng)), "x")
    return None


def _ci(pq, n_boot: int, seed: int) -> dict:
    if pq is None:
        return {"value": None, "lo": None, "hi": None, "n_questions": 0}
    return bootstrap_ci(pq, n_boot=n_boot, seed=seed)


def metrics_view(
    led: dict, views: list[dict], config: dict | None, n_boot: int = 2000, seed: int = 0
) -> dict:
    """``views`` are the pipeline diagram's views ({id, label}, persona views as ``p:<persona>``), reference first."""
    config = config or {}
    pipe = config.get("pipeline") or {}
    sentence_range = {p: tuple(r) for p, r in (pipe.get("sentence_range") or {}).items()}
    summary = led["summary"]
    personas = [
        {"id": v["id"][2:], "label": v["label"]}
        for v in views
        if v["id"].startswith("p:") and v["id"][2:] in summary.get("personas", {})
    ]
    table = metric_table(led, [p["id"] for p in personas])

    groups = []
    for title, rows in GROUPS:
        out_rows = []
        for key, label, better, help_ in rows:
            values = {}
            for p in personas:
                pq = table.get((p["id"], key)) or _per_question(led, p["id"], key, sentence_range)
                ci = _ci(pq, n_boot, seed)
                # the point estimate is the one in the summary, so the section and the table always agree
                ci["value"] = summary["personas"][p["id"]].get(key)
                values[p["id"]] = ci
            if any(v["value"] is not None for v in values.values()):
                out_rows.append(
                    {"key": key, "label": label, "better": better, "help": help_, "values": values}
                )
        if out_rows:
            groups.append({"title": title, "rows": out_rows})

    k_cand = pipe.get("candidates_k")
    k_final = (pipe.get("selector") or {}).get("k")
    retrieval_rows = [
        (
            "context_recall_at_k",
            f"Context recall, top {k_cand}" if k_cand else "Context recall, candidates",
            "Share of reference claims with a supporting chunk among the retriever's candidates.",
        ),
        (
            "context_recall_final",
            f"Context recall, top {k_final}" if k_final else "Context recall, final context",
            "Share of reference claims with a supporting chunk in the reader's context.",
        ),
        (
            "chunk_precision",
            "Chunk precision",
            "Share of the reader's chunks that support at least one gold claim.",
        ),
    ]
    retrieval = []
    for key, label, help_ in retrieval_rows:
        ci = _ci(table.get(("retrieval", key)), n_boot, seed)
        ci["value"] = summary["retrieval"].get(key)
        if ci["value"] is not None:
            retrieval.append({"key": key, "label": label, "help": help_, **ci})

    ac = led["answer_claims"]
    composition = {}
    for p in personas:
        counts = ac.loc[ac["persona"] == p["id"], "label"].value_counts()
        total = int(counts.sum())
        composition[p["id"]] = {
            "n": total,
            "parts": [
                {
                    "key": k,
                    "label": COMPOSITION[k],
                    "n": int(counts.get(k, 0)),
                    "share": counts.get(k, 0) / total,
                }
                for k in ORDER
                if total and counts.get(k, 0)
            ],
        }

    def per_persona(key: str, fmt: str) -> list[str] | None:
        vals = [summary["personas"][p["id"]].get(key) for p in personas]
        return None if all(v is None for v in vals) else ["n/a" if v is None else fmt.format(v) for v in vals]

    other = {
        "latency": per_persona("median_latency_s", "{:.1f} s"),
        "sentences": per_persona("avg_sentences", "{:.1f}"),
    }
    return {
        "n_questions": summary.get("n_questions"),
        "personas": personas,
        "groups": groups,
        "retrieval": retrieval,
        "composition": composition,
        "composition_keys": [{"key": k, "label": COMPOSITION[k]} for k in ORDER],
        "other": other,
    }


def pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.0f}%"
