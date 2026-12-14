"""``--dry-run`` estimates: upper bounds on model calls before anything is spent.

Exact counts are unknowable before running (answers decide how many answer claims there are, and the cache
decides what is new), so these are upper bounds from the dataset, the answer key when it exists, and the config.
"""

from __future__ import annotations

from .config import Config
from .text import n_sentences
from .types import Question


def _claims(q: Question, key: dict | None) -> dict[str, int]:
    if key and q.qid in key:
        return {p: len(c) for p, c in key[q.qid]["claims"].items()}
    return {p: max(1, n_sentences(g)) for p, g in q.gold.items()}


def estimate(
    cfg: Config, dataset: dict[str, Question], key: dict | None, done: set[str] | None = None
) -> dict:
    done = done or set()
    todo = [q for qid, q in dataset.items() if qid not in done]
    personas = list(cfg.pipeline.personas) or sorted({p for q in dataset.values() for p in q.personas})
    K, k = cfg.pipeline.candidates_k, cfg.pipeline.selector.k
    max_ans = {p: (cfg.pipeline.sentence_range.get(p) or (1, 5))[1] for p in personas}
    keys = sum(len(q.gold) for q in dataset.values() if not key or q.qid not in key)
    probe = score = 0
    for q in todo:
        claims = _claims(q, key)
        probe += sum(claims.values()) * cfg.probe.k
        score += k  # chunk relevance
        for p in personas:
            if p in claims:
                score += 1 + claims[p] * (K + k + 1) + 2 * max_ans[p]
    stages = len(cfg.counterfactual.stages)
    counterfactual_llm = (
        min(cfg.counterfactual.sample, len(dataset)) * stages * (1 + len(cfg.counterfactual.controls))
    )
    return {
        "questions_to_run": len(todo),
        "rag_llm_calls_run": len(todo) * len(personas),
        "judge_calls_keys": keys,
        "judge_calls_probe_max": probe,
        "judge_calls_score_max": score,
        "rag_llm_calls_counterfactual_max": counterfactual_llm,
        "note": "judge counts are upper bounds; cached verdicts and early stops make real counts lower",
    }
