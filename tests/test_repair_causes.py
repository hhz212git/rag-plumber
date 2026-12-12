from __future__ import annotations

import random

import pytest
from typer.testing import CliRunner

from ragplumber.causes import assign_causes, cause_table
from ragplumber.cli import app
from ragplumber.config import CausesCfg
from ragplumber.io import read_json
from ragplumber.ledger import build_gold_ledger
from ragplumber.probe import probe_key
from ragplumber.repair import (
    _slots,
    format_summary,
    placebo_context,
    repair_ledger,
    repair_summary,
    repaired_context,
    run_repair,
    sample_questions,
)

STAGES = ["not_retrieved", "dropped_at_consolidation", "retrieved_not_used"]


@pytest.fixture
def probed(toy_run, toy_store, verdicts):
    cov = probe_key(toy_run["key"], toy_store, verdicts, 20, toy_run["dir"] / "cov.json", log=lambda *_: None)
    gold = build_gold_ledger(toy_run["dataset"], toy_run["key"], toy_run["scores"], cov)
    return {**toy_run, "coverage": cov, "gold": gold}


def _repair(p, verdicts, stages=STAGES, path="repair.jsonl", **kw):
    return run_repair(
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


def test_repaired_contexts_keep_k(probed):
    row, score = probed["run"]["q1"], probed["scores"]["q1"]
    ctx = repaired_context("dropped_at_consolidation", row, score, [row["candidates"][1]])
    assert [c["chunk_id"] for c in ctx] == ["A#0", "A#1"]  # C#0 (supports nothing) was replaced
    row3, score3 = probed["run"]["q3"], probed["scores"]["q3"]
    moved = repaired_context("retrieved_not_used", row3, score3, [row3["final"][2]])
    assert [c["chunk_id"] for c in moved] == ["D#1", "D#0", "C#0"]
    plac = placebo_context("retrieved_not_used", row3, score3, 1, [], random.Random(0))
    assert plac[0]["chunk_id"] == "C#0" and len(plac) == 3


def test_repair_recovers_and_controls_do_not(probed, verdicts):
    rows = _repair(probed, verdicts)
    led = repair_ledger(rows)
    tgt = led[led.kind == "target"]
    by_arm = tgt.groupby(["stage", "arm"])["covered"].mean().to_dict()
    for stage in STAGES:
        assert by_arm[(stage, "repair")] == 1.0
        assert by_arm[(stage, "rerun")] == 0.0
        assert by_arm[(stage, "placebo")] == 0.0
    was = led[(led.kind == "was_covered") & (led.arm == "repair")]
    assert was["covered"].all()  # no collateral loss on the toy data


def test_repair_summary_metrics(probed, verdicts):
    led = repair_ledger(_repair(probed, verdicts))
    s = repair_summary(led, probed["gold"], n_boot=200)
    d = s["dropped_at_consolidation"]
    assert d["recovery_rate"]["value"] == 1.0 and d["net_recovery"]["diff"] == 1.0
    assert d["collateral_loss"]["diff"] == 0.0
    # engineering claims: 7 total, 3 answered; fixing consolidation recovers its 1 lost claim
    assert d["claim_recall_micro_now"] == pytest.approx(3 / 7, abs=1e-4)
    assert d["recoverable_claim_recall"]["value"] == pytest.approx(4 / 7, abs=1e-4)
    assert "dropped_at_consolidation" in format_summary(s)


def test_repair_is_resume_safe(probed, verdicts):
    first = _repair(probed, verdicts, stages=["dropped_at_consolidation"])
    calls = {"n": 0}
    real = probed["pipeline"].answer

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    probed["pipeline"].answer = counting
    again = _repair(probed, verdicts, stages=["dropped_at_consolidation"])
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


def test_cli_causes_and_repair(tmp_path):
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
    res = runner.invoke(app, ["repair", "-c", cfg, "--dry-run"])
    assert '"rag_llm_calls_max": 9' in res.output
    res = runner.invoke(app, ["repair", "-c", cfg, "--n-boot", "100"])
    assert res.exit_code == 0, res.output
    s = read_json(d / "runs" / "toy" / "repair_summary.json")
    assert set(s) == set(STAGES)
    assert all(v["net_recovery"]["diff"] == 1.0 for v in s.values())
