"""The counterfactual test: for claims lost at a stage, give the reader the context that stage should have produced,
ask again, and count what the answer now covers. Nothing in the pipeline is changed.

It checks each diagnosis (if the evidence had arrived, would the claim have been answered?) and estimates what fixing
a stage is worth. That estimate is a ceiling: the test supplies exactly the right evidence, which a real fix won't.

For each stage under test, a seeded sample of questions that lose at least one claim at that stage is re-asked
three ways (arms):

- **counterfactual**: the evidence put back (inserted, swapped in, or moved to the front; k stays fixed)
- **rerun** (control): the original context, unchanged; measures run-to-run noise
- **placebo** (control): an irrelevant chunk inserted or moved the same way; measures the disruption of any swap

Net recovery = counterfactual recovery minus rerun recovery. Collateral loss = claims covered before that the
counterfactual answer drops, minus the placebo's rate.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import Verdicts
from .io import append_jsonl, read_jsonl
from .stats import PerQuestion, bootstrap_ci, paired_bootstrap, per_question
from .types import Chunk, Question

ARMS = ("counterfactual", "rerun", "placebo")
OLD_ARMS = {"repair": "counterfactual"}  # records written before the rename


def sample_questions(
    gold: pd.DataFrame, stage: str, personas_by_qid: dict[str, list[str]], n: int, seed: int
) -> list[str]:
    lost = gold[
        (gold["label"] == stage)
        & gold.apply(lambda r: r["persona"] in personas_by_qid.get(r["qid"], []), axis=1)
    ]
    qids = sorted(lost["qid"].unique())
    rng = random.Random(f"{seed}:{stage}")
    return sorted(rng.sample(qids, min(n, len(qids))))


def _protected_positions(score: dict, n_final: int) -> set[int]:
    """Final positions that support at least one gold claim (of any persona); put-back evidence never overwrites them."""
    prot = set()
    for ps in score["personas"].values():
        prot |= {p for p in ps["gold"]["final_support"] if p is not None}
    return {p for p in prot if p < n_final}


def _slots(n_final: int, protected: set[int], n_needed: int) -> list[int]:
    free = [i for i in reversed(range(n_final)) if i not in protected]  # lowest-ranked first
    rest = [i for i in reversed(range(n_final)) if i in protected]
    return (free + rest)[:n_needed]


def _evidence(stage: str, lost: pd.DataFrame, row: dict, coverage: dict | None) -> list[dict]:
    ev: dict[str, dict] = {}
    for r in lost.itertuples():
        i = int(r.claim_id.rsplit(":", 1)[1])
        if stage == "not_retrieved":
            probe = ((coverage or {}).get(r.qid, {}).get(r.persona) or [{}] * (i + 1))[i]
            ch = probe.get("chunk")
        elif stage == "dropped_at_consolidation":
            ch = row["candidates"][int(r.cand_rank)]
        elif stage == "retrieved_not_used":
            ch = row["final"][int(r.final_pos)]
        else:  # missing_from_corpus: a synthetic chunk stating the claim (an upper bound, off by default)
            ch = {
                "doc_id": "__counterfactual__",
                "chunk_id": f"__counterfactual__#{r.claim_id}",
                "text": r.claim,
                "source": "counterfactual",
                "index": -1,
            }
        if ch:
            ev.setdefault(ch["chunk_id"], ch)
    return list(ev.values())


def counterfactual_context(stage: str, row: dict, score: dict, evidence: list[dict]) -> list[dict]:
    final = [dict(c) for c in row["final"]]
    if stage == "retrieved_not_used":
        ids = {c["chunk_id"] for c in evidence}
        return [c for c in final if c["chunk_id"] in ids] + [c for c in final if c["chunk_id"] not in ids]
    k = len(final)
    evidence = [c for c in evidence if c["chunk_id"] not in {f["chunk_id"] for f in final}][:k]
    for slot, ch in zip(_slots(k, _protected_positions(score, k), len(evidence)), evidence, strict=True):
        final[slot] = dict(ch)
    return final


def placebo_context(
    stage: str, row: dict, score: dict, n_moved: int, pool: list[dict], rng: random.Random
) -> list[dict]:
    final = [dict(c) for c in row["final"]]
    protected = _protected_positions(score, len(final))
    if stage == "retrieved_not_used":
        movable = [i for i in range(len(final)) if i not in protected]
        if not movable:
            return final
        moved = [final[i] for i in rng.sample(movable, min(n_moved, len(movable)))]
        ids = {c["chunk_id"] for c in moved}
        return moved + [c for c in final if c["chunk_id"] not in ids]
    ids = {c["chunk_id"] for c in final}
    choices = [c for c in pool if c["chunk_id"] not in ids]
    picks = rng.sample(choices, min(n_moved, len(choices)))
    for slot, ch in zip(_slots(len(final), protected, len(picks)), picks, strict=True):
        final[slot] = dict(ch)
    return final


def _placebo_pool(run: dict[str, dict], qid: str, claims: list[str], verdicts: Verdicts) -> list[dict]:
    """Final chunks of *other* questions that support none of this question's gold claims."""
    pool: dict[str, dict] = {}
    for other, row in sorted(run.items()):
        if other == qid:
            continue
        for ch in row["final"]:
            if ch["chunk_id"] not in pool and not any(verdicts.supports(c, ch["text"]) for c in claims):
                pool[ch["chunk_id"]] = ch
    return list(pool.values())


def _chunks(records: list[dict]) -> list[Chunk]:
    return [Chunk.from_record(r) for r in records]


def run_counterfactual(
    pipeline,
    gold: pd.DataFrame,
    dataset: dict[str, Question],
    run: dict[str, dict],
    scores: dict[str, dict],
    key: dict,
    coverage: dict | None,
    verdicts: Verdicts,
    stages: list[str],
    sample: int,
    seed: int,
    arms: tuple[str, ...] = ARMS,
    personas: list[str] | None = None,
    out_path: str | Path = "counterfactual.jsonl",
    log=print,
) -> list[dict]:
    """Run every arm for every sampled (question, stage). Resume-safe on (qid, persona, stage, arm)."""
    rows = [{**r, "arm": OLD_ARMS.get(r["arm"], r["arm"])} for r in read_jsonl(out_path)]
    done = {(r["qid"], r["persona"], r["stage"], r["arm"]) for r in rows}
    personas_by_qid = {q: (personas or [dataset[q].reference]) for q in scores}
    for stage in stages:
        if stage == "not_retrieved" and coverage is None:
            log("not_retrieved needs the corpus probe (run `ragplumber probe`); skipped")
            continue
        qids = sample_questions(gold, stage, personas_by_qid, sample, seed)
        log(f"{stage}: {len(qids)} questions sampled")
        for qid in qids:
            q, row, score = dataset[qid], run[qid], scores[qid]
            for persona in personas_by_qid[qid]:
                g = gold[(gold["qid"] == qid) & (gold["persona"] == persona)]
                lost = g[g["label"] == stage]
                if lost.empty:
                    continue
                evidence = _evidence(stage, lost, row, coverage)
                if not evidence:
                    continue
                covered_before = g[g["answered"]]
                rng = random.Random(f"{seed}:{stage}:{qid}:{persona}")
                contexts = {
                    "counterfactual": counterfactual_context(stage, row, score, evidence),
                    "rerun": [dict(c) for c in row["final"]],
                    "placebo": placebo_context(
                        stage,
                        row,
                        score,
                        len(evidence),
                        _placebo_pool(run, qid, key[qid]["claims"][persona], verdicts),
                        rng,
                    ),
                }
                for arm in arms:
                    if (qid, persona, stage, arm) in done:
                        continue
                    answer = pipeline.answer(q.question, _chunks(contexts[arm]), persona)
                    rec = {
                        "qid": qid,
                        "persona": persona,
                        "stage": stage,
                        "arm": arm,
                        "context": [c["chunk_id"] for c in contexts[arm]],
                        "answer": answer,
                        "target": [
                            {"claim_id": r.claim_id, "covered": verdicts.supports(r.claim, answer)}
                            for r in lost.itertuples()
                        ],
                        "was_covered": [
                            {"claim_id": r.claim_id, "covered": verdicts.supports(r.claim, answer)}
                            for r in covered_before.itertuples()
                        ],
                    }
                    append_jsonl(out_path, rec)
                    rows.append(rec)
                    done.add((qid, persona, stage, arm))
                    log(f"tested {stage} {qid} {persona} {arm}")
    return rows


def counterfactual_ledger(rows: list[dict]) -> pd.DataFrame:
    recs = [
        {
            "qid": r["qid"],
            "persona": r["persona"],
            "stage": r["stage"],
            "arm": OLD_ARMS.get(r["arm"], r["arm"]),
            "kind": kind,
            "claim_id": t["claim_id"],
            "covered": t["covered"],
        }
        for r in rows
        for kind in ("target", "was_covered")
        for t in r[kind]
    ]
    return pd.DataFrame(recs, columns=["qid", "persona", "stage", "arm", "kind", "claim_id", "covered"])


def _pq(df: pd.DataFrame, value: str) -> PerQuestion:
    return per_question(df.assign(v=df[value].astype(float)), "v")


def counterfactual_summary(
    ledger: pd.DataFrame, gold: pd.DataFrame, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Recovery, net recovery, collateral loss and recoverable claim recall (a ceiling) per stage, with bootstrap
    intervals."""
    out: dict = {}
    if ledger.empty:
        return out
    personas = sorted(ledger["persona"].unique())
    g = gold[gold["persona"].isin(personas)]
    n_gold = len(g)
    base_recall = float(g["answered"].mean()) if n_gold else float("nan")
    for stage, s in ledger.groupby("stage", sort=False):
        tgt = s[s["kind"] == "target"]
        was = s[s["kind"] == "was_covered"].assign(lost=lambda d: ~d["covered"].astype(bool))
        arm = {a: tgt[tgt["arm"] == a] for a in ARMS}
        rec = bootstrap_ci(_pq(arm["counterfactual"], "covered"), n_boot, seed)
        net = (
            paired_bootstrap(
                _pq(arm["rerun"], "covered"), _pq(arm["counterfactual"], "covered"), n_boot, seed
            )
            if len(arm["rerun"])
            else None
        )
        coll = None
        if len(was[was["arm"] == "placebo"]):
            coll = paired_bootstrap(
                _pq(was[was["arm"] == "placebo"], "lost"),
                _pq(was[was["arm"] == "counterfactual"], "lost"),
                n_boot,
                seed,
            )
        lost_total = int((g["label"] == stage).sum())
        net_v = net["diff"] if net else rec["value"]
        recoverable = None
        if n_gold and net_v is not None:
            scale = lost_total / n_gold
            lo = net["lo"] if net else rec["lo"]
            hi = net["hi"] if net else rec["hi"]
            recoverable = {
                "value": round(base_recall + scale * net_v, 4),
                "lo": round(base_recall + scale * lo, 4) if lo is not None else None,
                "hi": round(base_recall + scale * hi, 4) if hi is not None else None,
            }
        out[stage] = {
            "n_questions": int(tgt["qid"].nunique()),
            "n_target_claims": int(len(arm["counterfactual"])),
            "lost_claims_total": lost_total,
            "recovery_rate": rec,
            "rerun_recovery": _f(arm["rerun"]["covered"].mean()) if len(arm["rerun"]) else None,
            "placebo_recovery": _f(arm["placebo"]["covered"].mean()) if len(arm["placebo"]) else None,
            "net_recovery": net,
            "collateral_loss": coll,
            "claim_recall_micro_now": round(base_recall, 4) if n_gold else None,
            "recoverable_claim_recall": recoverable,
        }
    return out


def _f(x) -> float | None:
    return None if x is None or np.isnan(x) else round(float(x), 4)


def format_summary(summary: dict) -> str:
    lines = [
        "| stage | questions | recovery (95% CI) | rerun | placebo | net recovery (95% CI) | collateral | claim recall (micro) now -> ceiling if fixed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def ci(d):
        if not d or d.get("value", d.get("diff")) is None:
            return "n/a"
        v = d.get("value", d.get("diff"))
        return f"{v:.2f} ({d['lo']:.2f} to {d['hi']:.2f})" if d.get("lo") is not None else f"{v:.2f}"

    for stage, s in summary.items():
        coll = s["collateral_loss"]["diff"] if s["collateral_loss"] else None
        rec = s["recoverable_claim_recall"]
        lines.append(
            f"| {stage} | {s['n_questions']} | {ci(s['recovery_rate'])} | {_fmt(s['rerun_recovery'])} | {_fmt(s['placebo_recovery'])} "
            f"| {ci(s['net_recovery'])} | {_fmt(coll)} | {_fmt(s['claim_recall_micro_now'])} -> {ci(rec)} |"
        )
    return "\n".join(lines)


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"
