"""The counterfactual test: for claims lost at a stage, fix that stage's output, let the rest of the pipeline run
as it is, and count what the answer now covers. Nothing in the pipeline is changed.

It checks each diagnosis (if the stage had done its job, would the claim reach the answer?) and estimates what fixing
a stage is worth. That estimate is a ceiling: the test supplies exactly the right evidence, which a real fix won't.

How the evidence is put back, by stage:

- **the vector store** (``missing_from_corpus``): a chunk with the fact is added to the index. For a fact split across two
  neighbouring chunks, it is the two joined; with ``synthetic_chunks`` on, a fact no chunk contains is added as the
  claim's own text (a best case). The chunk is scored against the question with the pipeline's embedder and enters
  the candidates only if it ranks in the top k, then the consolidator and the reader run.
- **the retriever** (``not_retrieved``): the chunk the corpus probe found is placed first among the candidates, in
  place of the lowest-ranked candidate that supports no gold claim; then the consolidator and the reader run.
- **the consolidator** (``dropped_at_consolidation``): the dropped candidate replaces the lowest-ranked final chunk
  that supports no gold claim; then the reader runs.

For each claim still lost, the record says where it was lost again: the retriever, the consolidator or the reader.

For each stage under test, a seeded sample of questions that lose at least one claim at that stage is re-asked
three ways (arms):

- **counterfactual**: the evidence put back as above (k stays fixed)
- **rerun** (control): the original context, unchanged; measures run-to-run noise
- **placebo** (control): an irrelevant chunk put in the same way; measures the disruption of any change

Net recovery = counterfactual recovery minus rerun recovery. Collateral loss = claims covered before that the
counterfactual answer drops, minus the placebo's rate.

The reader isn't tested: claims lost there were already in its context, and a better reader means changing the reader
itself, which no change to its input can stand in for. Records for the reader in older runs are ignored.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import Verdicts
from .causes import boundary_pair
from .config import CF_STAGES
from .io import append_jsonl, read_jsonl
from .stats import PerQuestion, bootstrap_ci, paired_bootstrap, per_question
from .types import Chunk, Question

ARMS = ("counterfactual", "rerun", "placebo")
OLD_ARMS = {"repair": "counterfactual"}  # records written before the rename
ARM_NAMES = {"counterfactual": "evidence put back", "rerun": "unchanged rerun", "placebo": "placebo swap"}
LOST_AT = ("retriever", "consolidator", "reader")
# Stages whose evidence goes in upstream of the reader and runs through the rest of the pipeline. Rows for these
# stages written before that (version < 2) put the evidence straight into the reader's context.
THROUGH_PIPELINE = {"missing_from_corpus", "not_retrieved"}
VERSION = 2
STAGE_NAMES = {
    "missing_from_corpus": "the vector store",
    "not_retrieved": "the retriever",
    "dropped_at_consolidation": "the consolidator",
}


def eligible_claims(gold: pd.DataFrame, stage: str, synthetic: bool = False) -> pd.DataFrame:
    """Lost claims at ``stage`` the test can put evidence back for. At the vector store, that is facts split across two
    neighbouring chunks, plus facts no chunk contains when ``synthetic`` is on."""
    g = gold[gold["label"] == stage]
    if stage == "missing_from_corpus" and not synthetic and "causes" in g:
        g = g[g["causes"].fillna("").str.contains("chunk_boundary_split")]
    return g


def sample_questions(
    gold: pd.DataFrame,
    stage: str,
    personas_by_qid: dict[str, list[str]],
    n: int,
    seed: int,
    synthetic: bool = False,
) -> list[str]:
    lost = eligible_claims(gold, stage, synthetic)
    lost = lost[lost.apply(lambda r: r["persona"] in personas_by_qid.get(r["qid"], []), axis=1)]
    qids = sorted(lost["qid"].unique())
    rng = random.Random(f"{seed}:{stage}")
    return sorted(rng.sample(qids, min(n, len(qids))))


def _protected_positions(score: dict, n_final: int) -> set[int]:
    """Final positions that support at least one gold claim (of any persona); put-back evidence never overwrites them."""
    prot = set()
    for ps in score["personas"].values():
        prot |= {p for p in ps["gold"]["final_support"] if p is not None}
    return {p for p in prot if p < n_final}


def _protected_candidates(score: dict, n: int) -> set[int]:
    """Candidate positions that support at least one gold claim (of any persona)."""
    prot = set()
    for ps in score["personas"].values():
        prot |= {p for p in ps["gold"].get("cand_support", []) if p is not None}
    return {p for p in prot if p < n}


def _slots(n_final: int, protected: set[int], n_needed: int) -> list[int]:
    free = [i for i in reversed(range(n_final)) if i not in protected]  # lowest-ranked first
    rest = [i for i in reversed(range(n_final)) if i in protected]
    return (free + rest)[:n_needed]


def joined_chunk(first, second) -> dict:
    """Two neighbouring chunks as one, the way a chunker that kept the fact together would have cut it."""
    return {
        "doc_id": first.doc_id,
        "chunk_id": f"{first.chunk_id}+{second.chunk_id}",
        "text": first.text + " " + second.text,
        "source": first.source,
        "index": first.index,
        "replaces": [first.chunk_id, second.chunk_id],
    }


def _evidence(
    stage: str,
    lost: pd.DataFrame,
    row: dict,
    coverage: dict | None,
    store=None,
    verdicts: Verdicts | None = None,
    probe_k: int = 20,
    synthetic: bool = False,
) -> dict[str, dict]:
    """The chunk to put back for each lost claim, by claim id. Claims with nothing to put back are left out."""
    ev: dict[str, dict] = {}
    for r in lost.itertuples():
        i = int(r.claim_id.rsplit(":", 1)[1])
        ch = None
        if stage == "not_retrieved":
            probe = ((coverage or {}).get(r.qid, {}).get(r.persona) or [{}] * (i + 1))[i]
            ch = probe.get("chunk")
        elif stage == "dropped_at_consolidation":
            ch = row["candidates"][int(r.cand_rank)]
        elif stage == "missing_from_corpus":
            pair = (
                boundary_pair(r.claim, store, verdicts, probe_k) if store is not None and verdicts else None
            )
            if pair:
                ch = joined_chunk(*pair)
            elif synthetic:  # a chunk stating the claim: a best case
                ch = {
                    "doc_id": "__counterfactual__",
                    "chunk_id": f"__counterfactual__#{r.claim_id}",
                    "text": r.claim,
                    "source": "counterfactual",
                    "index": -1,
                }
        if ch:
            ev[r.claim_id] = dict(ch)
    return ev


def _unique(chunks: list[dict], exclude: set[str] = frozenset()) -> list[dict]:
    out: dict[str, dict] = {}
    for c in chunks:
        if c["chunk_id"] not in exclude:
            out.setdefault(c["chunk_id"], dict(c))
    return list(out.values())


def counterfactual_context(stage: str, row: dict, score: dict, evidence: list[dict]) -> list[dict]:
    """The consolidator stage: the dropped candidates replace the lowest-ranked final chunks that support no gold
    claim."""
    final = [dict(c) for c in row["final"]]
    k = len(final)
    evidence = _unique(evidence, {f["chunk_id"] for f in final})[:k]
    for slot, ch in zip(_slots(k, _protected_positions(score, k), len(evidence)), evidence, strict=True):
        final[slot] = dict(ch)
    return final


def placebo_context(
    stage: str, row: dict, score: dict, n_moved: int, pool: list[dict], rng: random.Random
) -> list[dict]:
    final = [dict(c) for c in row["final"]]
    protected = _protected_positions(score, len(final))
    ids = {c["chunk_id"] for c in final}
    choices = [c for c in pool if c["chunk_id"] not in ids]
    picks = rng.sample(choices, min(n_moved, len(choices)))
    for slot, ch in zip(_slots(len(final), protected, len(picks)), picks, strict=True):
        final[slot] = dict(ch)
    return final


def retriever_candidates(row: dict, score: dict, chunks: list[dict]) -> list[dict]:
    """The retriever stage: ``chunks`` go first among the candidates, in place of the lowest-ranked candidates that
    support no gold claim, so k stays fixed."""
    cands = [dict(c) for c in row["candidates"]]
    k = len(cands)
    add = _unique(chunks, {c["chunk_id"] for c in cands})[:k]
    drop = set(_slots(k, _protected_candidates(score, k), len(add)))
    return (add + [c for i, c in enumerate(cands) if i not in drop])[:k]


def vector_store_candidates(question: str, row: dict, chunks: list[dict], embedder) -> list[dict]:
    """The vector store stage: ``chunks`` are scored against the question with the pipeline's embedder and slotted into
    the candidates where they rank, as if they had been in the index; the list is then cut back to k, so a chunk
    that doesn't rank in the top k isn't retrieved. The retriever's own order is kept. A joined chunk takes the place
    of the two it was made from, as re-chunking would."""
    k = len(row["candidates"])
    gone = {i for c in chunks for i in c.get("replaces", [])}
    cands = [dict(c) for c in row["candidates"] if c["chunk_id"] not in gone]
    add = _unique(chunks, {c["chunk_id"] for c in cands})
    if not add or not k:
        return cands
    q = np.asarray(embedder.embed([question])[0], dtype=np.float32)
    vecs = np.asarray(embedder.embed([c["text"] for c in cands] + [c["text"] for c in add]), dtype=np.float32)
    sims = vecs @ q
    ranked = [(float(sims[i]), c) for i, c in enumerate(cands)]
    for j, c in enumerate(add):
        s = float(sims[len(cands) + j])
        pos = next((i for i, (t, _) in enumerate(ranked) if s > t), len(ranked))
        ranked.insert(pos, (s, c))
    return [c for _, c in ranked[:k]]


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


def _records(chunks) -> list[dict]:
    return [c.to_record() if isinstance(c, Chunk) else dict(c) for c in chunks]


def stale(r: dict) -> bool:
    """A row from before the vector store and retriever stages ran through the rest of the pipeline."""
    return r["stage"] in THROUGH_PIPELINE and r.get("version", 1) < VERSION


def _arms(
    stage: str, pipeline, question: str, row: dict, score: dict, evidence: list[dict], placebo: list[dict]
) -> dict[str, tuple[list[dict] | None, list[dict]]]:
    """(candidates, final) per arm. Candidates are None when the arm starts at the reader."""
    original = [dict(c) for c in row["final"]]
    if stage == "dropped_at_consolidation":
        return {
            "counterfactual": (None, counterfactual_context(stage, row, score, evidence)),
            "rerun": (None, original),
            "placebo": (None, placebo),
        }
    if stage == "not_retrieved":
        cands = {
            "counterfactual": retriever_candidates(row, score, evidence),
            "placebo": retriever_candidates(row, score, placebo),
        }
    else:
        embedder = pipeline.embedder
        cands = {
            "counterfactual": vector_store_candidates(question, row, evidence, embedder),
            "placebo": vector_store_candidates(question, row, placebo, embedder),
        }
    out = {a: (c, _records(pipeline.select(question, _chunks(c)))) for a, c in cands.items()}
    out["rerun"] = (None, original)
    return out


def _lost_at(chunk_id: str, candidates: list[dict] | None, final: list[dict]) -> str:
    if candidates is not None and chunk_id not in {c["chunk_id"] for c in candidates}:
        return "retriever"
    if chunk_id not in {c["chunk_id"] for c in final}:
        return "consolidator"
    return "reader"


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
    store=None,
    probe_k: int = 20,
    synthetic: bool = False,
) -> list[dict]:
    """Run every arm for every sampled (question, stage). Resume-safe on (qid, persona, stage, arm)."""
    rows = [{**r, "arm": OLD_ARMS.get(r["arm"], r["arm"])} for r in read_jsonl(out_path)]
    done = {(r["qid"], r["persona"], r["stage"], r["arm"]) for r in rows if not stale(r)}
    personas_by_qid = {q: (personas or [dataset[q].reference]) for q in scores}
    for stage in stages:
        if stage not in CF_STAGES:
            log(f"{stage}: not testable by the counterfactual test; skipped")
            continue
        if stage == "not_retrieved" and coverage is None:
            log("not_retrieved needs the corpus probe (run `ragplumber probe`); skipped")
            continue
        if stage == "missing_from_corpus" and getattr(pipeline, "embedder", None) is None:
            log("missing_from_corpus needs the pipeline's embedder to add a chunk to the index; skipped")
            continue
        qids = sample_questions(gold, stage, personas_by_qid, sample, seed, synthetic)
        log(f"{stage}: {len(qids)} questions sampled")
        for qid in qids:
            q, row, score = dataset[qid], run[qid], scores[qid]
            for persona in personas_by_qid[qid]:
                g = gold[(gold["qid"] == qid) & (gold["persona"] == persona)]
                by_claim = _evidence(
                    stage, g[g["label"] == stage], row, coverage, store, verdicts, probe_k, synthetic
                )
                if not by_claim:
                    continue
                lost = g[g["claim_id"].isin(by_claim)]
                evidence = _unique(list(by_claim.values()))
                covered_before = g[g["answered"]]
                rng = random.Random(f"{seed}:{stage}:{qid}:{persona}")
                pool = _placebo_pool(run, qid, key[qid]["claims"][persona], verdicts)
                if stage == "dropped_at_consolidation":
                    placebo = placebo_context(stage, row, score, len(evidence), pool, rng)
                else:
                    ids = {c["chunk_id"] for c in row["candidates"]}
                    choices = [c for c in pool if c["chunk_id"] not in ids]
                    placebo = rng.sample(choices, min(len(evidence), len(choices)))
                contexts = None
                for arm in arms:
                    if (qid, persona, stage, arm) in done:
                        continue
                    if contexts is None:
                        contexts = _arms(stage, pipeline, q.question, row, score, evidence, placebo)
                    cands, final = contexts[arm]
                    answer = pipeline.answer(q.question, _chunks(final), persona)
                    target = []
                    for r in lost.itertuples():
                        covered = verdicts.supports(r.claim, answer)
                        t = {"claim_id": r.claim_id, "covered": covered}
                        if arm == "counterfactual":
                            t["chunk_id"] = by_claim[r.claim_id]["chunk_id"]
                            t["lost_at"] = None if covered else _lost_at(t["chunk_id"], cands, final)
                        target.append(t)
                    rec = {
                        "qid": qid,
                        "persona": persona,
                        "stage": stage,
                        "arm": arm,
                        "version": VERSION,
                        "candidates": [c["chunk_id"] for c in cands] if cands is not None else None,
                        "context": [c["chunk_id"] for c in final],
                        "answer": answer,
                        "target": target,
                        "was_covered": [
                            {"claim_id": r.claim_id, "covered": verdicts.supports(r.claim, answer)}
                            for r in covered_before.itertuples()
                        ],
                    }
                    append_jsonl(out_path, rec)
                    rows.append(rec)
                    done.add((qid, persona, stage, arm))
                    log(
                        f"tested question {qid} ({persona}) at {STAGE_NAMES.get(stage, stage)}: {ARM_NAMES[arm]}"
                    )
    return rows


def current(rows: list[dict]) -> list[dict]:
    """The rows that count: stages the test still covers, and for each (question, persona, stage, arm) the latest
    record, so a re-run of a stale row replaces it."""
    latest: dict[tuple, dict] = {}
    for r in rows:
        if r["stage"] in CF_STAGES:  # older runs also tested the reader
            latest[(r["qid"], r["persona"], r["stage"], OLD_ARMS.get(r["arm"], r["arm"]))] = r
    return list(latest.values())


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
            "lost_at": _row_lost_at(r, kind, t),
        }
        for r in current(rows)
        for kind in ("target", "was_covered")
        for t in r[kind]
    ]
    return pd.DataFrame(
        recs, columns=["qid", "persona", "stage", "arm", "kind", "claim_id", "covered", "lost_at"]
    )


def _row_lost_at(r: dict, kind: str, t: dict) -> str | None:
    """Where a target claim the counterfactual answer still missed was lost again. Rows from before this was recorded
    put the evidence straight into the reader's context, so the reader."""
    if kind != "target" or OLD_ARMS.get(r["arm"], r["arm"]) != "counterfactual" or t["covered"]:
        return None
    return t.get("lost_at") or "reader"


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
        still = arm["counterfactual"]["lost_at"].dropna().value_counts()
        out[stage] = {
            "n_questions": int(tgt["qid"].nunique()),
            "still_lost_at": {w: int(still.get(w, 0)) for w in LOST_AT},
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
