from __future__ import annotations

import pytest
from typer.testing import CliRunner

from ragplumber.causes import assign_causes, cause_table
from ragplumber.cli import app
from ragplumber.config import CausesCfg
from ragplumber.counterfactual import (
    _slots,
    counterfactual_context,
    counterfactual_ledger,
    counterfactual_summary,
    eligible_claims,
    format_summary,
    retriever_candidates,
    run_counterfactual,
    sample_questions,
    vector_store_candidates,
)
from ragplumber.embeddings import BowEmbedder
from ragplumber.io import read_json, write_jsonl
from ragplumber.ledger import build_gold_ledger
from ragplumber.probe import probe_key

STAGES = ["not_retrieved", "dropped_at_consolidation"]


@pytest.fixture
def probed(toy_run, toy_store, verdicts):
    cov = probe_key(toy_run["key"], toy_store, verdicts, 20, toy_run["dir"] / "cov.json", log=lambda *_: None)
    gold = build_gold_ledger(toy_run["dataset"], toy_run["key"], toy_run["scores"], cov)
    return {**toy_run, "coverage": cov, "gold": gold}


def _counterfactual(p, verdicts, stages=STAGES, path="counterfactual.jsonl", **kw):
    return run_counterfactual(
        p["pipeline"],
        p["gold"],
        p["dataset"],
        p["run"],
        p["scores"],
        p["key"],
        p["coverage"],
        verdicts,
        stages,
        sample=5,
        seed=7,
        out_path=p["dir"] / path,
        log=lambda *_: None,
        **kw,
    )


def test_slots_prefer_unprotected_lowest_ranked():
    assert _slots(5, {0, 4}, 2) == [3, 2]
    assert _slots(2, {0, 1}, 1) == [1]  # everything protected: overwrite the last


def test_counterfactual_contexts_keep_k(probed):
    row, score = probed["run"]["q1"], probed["scores"]["q1"]
    ctx = counterfactual_context("dropped_at_consolidation", row, score, [row["candidates"][1]])
    assert [c["chunk_id"] for c in ctx] == ["A#0", "A#1"]  # C#0 (supports nothing) was replaced


def test_retriever_stage_puts_the_chunk_first_among_the_candidates(probed):
    row, score = probed["run"]["q2"], probed["scores"]["q2"]
    b1 = {"doc_id": "B", "chunk_id": "B#1", "text": "LoRA injects low-rank matrices into each layer."}
    cands = retriever_candidates(row, score, [b1])
    assert [c["chunk_id"] for c in cands] == [
        "B#1",
        "B#0",
        "E#0",
    ]  # D#0, lowest and supporting nothing, made room


def test_vector_store_stage_slots_the_chunk_where_it_ranks(probed):
    row = probed["run"]["q3"]
    q = probed["dataset"]["q3"].question
    close = {
        "doc_id": "X",
        "chunk_id": "X#0",
        "text": "MMR penalizes chunks; a lambda parameter trades relevance for diversity.",
    }
    far = {"doc_id": "Y", "chunk_id": "Y#0", "text": "Bananas are rich in potassium."}
    emb = BowEmbedder()
    first = vector_store_candidates(q, row, [close], emb)
    assert first[0]["chunk_id"] == "X#0" and len(first) == len(row["candidates"])  # k stays fixed
    assert [c["chunk_id"] for c in first[1:]] == [c["chunk_id"] for c in row["candidates"][:-1]]  # order kept
    sims = {
        c["chunk_id"]: float(emb.embed([c["text"]])[0] @ emb.embed([q])[0]) for c in [*row["candidates"], far]
    }
    got = [c["chunk_id"] for c in vector_store_candidates(q, row, [far], emb)]
    above = sum(sims[c["chunk_id"]] >= sims["Y#0"] for c in row["candidates"])
    assert ("Y#0" in got) == (above < len(row["candidates"]))  # in only if it outranks a candidate


def test_vector_store_stage_runs_the_whole_pipeline(probed, verdicts, toy_store):
    """q1's marketing claim is split across A#0 and A#1: the two are joined, added to the index in their place, and
    the consolidator and reader run. q3's 1998 claim is in no chunk, so it's tested only with synthetic chunks."""
    both = ["engineering", "marketing"]
    assert set(eligible_claims(probed["gold"], "missing_from_corpus")["claim_id"]) == {
        "q1:marketing:0",
        "q3:engineering:2",
    }
    rows = _counterfactual(probed, verdicts, ["missing_from_corpus"], personas=both, store=toy_store)
    cf = [r for r in rows if r["arm"] == "counterfactual"]
    assert [t["claim_id"] for r in cf for t in r["target"]] == [
        "q1:marketing:0"
    ]  # 1998 has nothing to put back
    (r,) = cf
    assert r["version"] == 2 and r["candidates"][0] == "A#0+A#1" and "A#1" not in r["candidates"]
    assert r["context"][0] == "A#0+A#1"
    assert r["target"][0]["lost_at"] == "reader"  # marketing answers in one sentence, so the reader drops it
    syn = _counterfactual(
        probed,
        verdicts,
        ["missing_from_corpus"],
        path="syn.jsonl",
        personas=both,
        store=toy_store,
        synthetic=True,
    )
    assert {t["claim_id"] for r in syn if r["arm"] == "counterfactual" for t in r["target"]} == {
        "q1:marketing:0",
        "q3:engineering:2",
    }
    led = counterfactual_ledger(syn)
    assert set(led[led.kind == "target"].dropna(subset=["lost_at"])["lost_at"]) <= {
        "retriever",
        "consolidator",
        "reader",
    }


def test_a_claim_that_does_not_rank_is_lost_at_the_retriever(probed, verdicts, toy_store):
    class FarEmbedder(BowEmbedder):  # scores the synthetic chunk below every candidate
        def embed(self, texts):
            v = super().embed(texts)
            for i, t in enumerate(texts):
                if t == "MMR was introduced in 1998.":
                    v[i] = -v[i]
            return v

    probed["pipeline"].embedder = FarEmbedder()
    rows = _counterfactual(probed, verdicts, ["missing_from_corpus"], store=toy_store, synthetic=True)
    (r,) = [r for r in rows if r["arm"] == "counterfactual" and r["qid"] == "q3"]
    assert "__counterfactual__#q3:engineering:2" not in r["candidates"]
    assert r["target"][0]["lost_at"] == "retriever"
    s = counterfactual_summary(counterfactual_ledger(rows), probed["gold"], n_boot=50)
    assert s["missing_from_corpus"]["still_lost_at"]["retriever"] >= 1


def test_older_retriever_rows_are_asked_again(probed, verdicts):
    """Rows from before the retriever stage ran through the consolidator are re-asked, and the new ones count."""
    path = probed["dir"] / "old.jsonl"
    old = {
        "qid": "q2",
        "persona": "engineering",
        "stage": "not_retrieved",
        "arm": "repair",
        "context": [],
        "answer": "",
        "target": [{"claim_id": "q2:engineering:1", "covered": False}],
        "was_covered": [],
    }
    write_jsonl(path, [old])
    rows = _counterfactual(probed, verdicts, ["not_retrieved"], path="old.jsonl")
    led = counterfactual_ledger(rows)
    tgt = led[(led.kind == "target") & (led.arm == "counterfactual")]
    assert len(tgt) == 1 and tgt["covered"].all()  # the new row replaced the old one
    assert (
        counterfactual_ledger([old]).iloc[0]["lost_at"] == "reader"
    )  # old rows put the chunk in the reader's context


def test_reader_is_not_tested(probed, verdicts):
    """Claims lost at the reader were already in its context, so the test skips the stage and ignores old records."""
    from ragplumber.config import CounterfactualCfg

    assert CounterfactualCfg(stages=["dropped_at_consolidation", "retrieved_not_used"]).stages == [
        "dropped_at_consolidation"
    ]  # older configs still load
    with pytest.raises(ValueError):
        CounterfactualCfg(stages=["the_reader"])
    assert _counterfactual(probed, verdicts, stages=["retrieved_not_used"]) == []
    old = {
        "qid": "q3",
        "persona": "engineering",
        "stage": "retrieved_not_used",
        "arm": "repair",
        "target": [{"claim_id": "q3:engineering:0", "covered": False}],
        "was_covered": [],
    }
    assert counterfactual_ledger([old]).empty


def test_counterfactual_recovers_and_controls_do_not(probed, verdicts):
    rows = _counterfactual(probed, verdicts)
    led = counterfactual_ledger(rows)
    tgt = led[led.kind == "target"]
    by_arm = tgt.groupby(["stage", "arm"])["covered"].mean().to_dict()
    for stage in STAGES:
        assert by_arm[(stage, "counterfactual")] == 1.0
        assert by_arm[(stage, "rerun")] == 0.0
        assert by_arm[(stage, "placebo")] == 0.0
    was = led[(led.kind == "was_covered") & (led.arm == "counterfactual")]
    assert was["covered"].all()  # no collateral loss on the toy data


def test_counterfactual_summary_metrics(probed, verdicts):
    led = counterfactual_ledger(_counterfactual(probed, verdicts))
    s = counterfactual_summary(led, probed["gold"], n_boot=200)
    d = s["dropped_at_consolidation"]
    assert d["recovery_rate"]["value"] == 1.0 and d["net_recovery"]["diff"] == 1.0
    assert d["collateral_loss"]["diff"] == 0.0
    # engineering claims: 7 total, 3 answered; fixing consolidation recovers its 1 lost claim
    assert d["claim_recall_micro_now"] == pytest.approx(3 / 7, abs=1e-4)
    assert d["recoverable_claim_recall"]["value"] == pytest.approx(4 / 7, abs=1e-4)
    assert "dropped_at_consolidation" in format_summary(s)


def test_counterfactual_is_resume_safe(probed, verdicts):
    first = _counterfactual(probed, verdicts, stages=["dropped_at_consolidation"])
    calls = {"n": 0}
    real = probed["pipeline"].answer

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    probed["pipeline"].answer = counting
    again = _counterfactual(probed, verdicts, stages=["dropped_at_consolidation"])
    assert calls["n"] == 0 and len(again) == len(first)


def test_sampling_is_seeded(probed):
    personas = {q: ["engineering"] for q in probed["scores"]}
    a = sample_questions(probed["gold"], "not_retrieved", personas, 5, 7)
    assert a == sample_questions(probed["gold"], "not_retrieved", personas, 5, 7) == ["q2"]


def test_causes_on_toy(probed, toy_store, verdicts):
    gold = assign_causes(
        probed["gold"],
        probed["dataset"],
        probed["run"],
        probed["scores"],
        probed["coverage"],
        toy_store,
        verdicts,
        CausesCfg(),
        candidates_k=20,
        sentence_range={"engineering": (1, 5)},
    )
    c = gold.set_index("claim_id")["causes"].to_dict()
    assert c["q1:engineering:1"] == "redundancy_penalty"  # A#1 is the neighbour of the selected A#0
    assert c["q3:engineering:1"] == "mid_context"
    assert c["q3:engineering:2"] == "absent"
    assert c["q1:marketing:0"] == "chunk_boundary_split"  # the fact spans A#0 and A#1
    assert c["q1:engineering:0"] == ""  # answered claims get no cause
    assert set(cause_table(gold)["cause"]) >= {"redundancy_penalty", "mid_context"}


def test_rank_cutoff_and_length_cap(probed, toy_store, verdicts):
    gold = probed["gold"].copy()
    i = gold.index[gold.claim_id == "q1:engineering:1"][0]
    probed["run"]["q1"]["candidates"][1]["doc_id"] = "Z"  # no longer a neighbour
    out = assign_causes(
        gold,
        probed["dataset"],
        probed["run"],
        probed["scores"],
        probed["coverage"],
        toy_store,
        verdicts,
        CausesCfg(rank_cutoff_window=3),
        candidates_k=20,
        sentence_range={"engineering": (1, 1)},
    )
    assert out.loc[i, "causes"] == "unexplained"  # rank 1 sits inside the final k, so not a cutoff
    j = out.index[out.claim_id == "q3:engineering:1"][0]
    assert "length_cap" in out.loc[j, "causes"]  # the answer is at the 1-sentence limit


def test_cli_causes_and_counterfactual(tmp_path):
    runner = CliRunner()
    d = tmp_path / "toy"
    runner.invoke(app, ["init-toy", str(d)])
    cfg = str(d / "toy.yaml")
    for cmd in (
        ["keys", "build", "-c", cfg],
        ["probe", "-c", cfg],
        ["run", "-c", cfg],
        ["score", "-c", cfg],
        ["causes", "-c", cfg],
    ):
        res = runner.invoke(app, cmd)
        assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["counterfactual", "-c", cfg, "--dry-run"])
    assert '"rag_llm_calls_max": 6' in res.output
    assert (
        runner.invoke(app, ["repair", "-c", cfg, "--dry-run"]).output == res.output
    )  # the old name still works
    res = runner.invoke(app, ["counterfactual", "-c", cfg, "--n-boot", "100"])
    assert res.exit_code == 0, res.output
    s = read_json(d / "runs" / "toy" / "counterfactual_summary.json")
    assert set(s) == set(STAGES)
    assert all(v["net_recovery"]["diff"] == 1.0 for v in s.values())


def test_runs_from_before_the_rename_still_load(probed, verdicts, tmp_path):
    """Runs made when this was the repair test wrote repair*.* files and an arm called 'repair'."""
    from ragplumber.io import write_jsonl
    from ragplumber.runs import RunFiles

    rows = _counterfactual(probed, verdicts, path=tmp_path / "new.jsonl")
    write_jsonl(
        tmp_path / "repair.jsonl",
        [{**r, "arm": "repair" if r["arm"] == "counterfactual" else r["arm"]} for r in rows],
    )
    files = RunFiles(tmp_path)
    assert (
        files.counterfactual == tmp_path / "repair.jsonl"
        and files.counterfactual_summary.name == "counterfactual_summary.json"
    )
    again = _counterfactual(probed, verdicts, path=files.counterfactual)  # resumes: nothing left to ask
    assert {r["arm"] for r in again} == {"counterfactual", "rerun", "placebo"} and len(again) == len(rows)
    old = counterfactual_summary(counterfactual_ledger(again), probed["gold"], n_boot=200)
    new = counterfactual_summary(counterfactual_ledger(rows), probed["gold"], n_boot=200)
    assert old == new
