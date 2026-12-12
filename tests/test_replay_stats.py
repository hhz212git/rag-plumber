from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ragplumber.cli import app
from ragplumber.compare import compare, format_table
from ragplumber.config import SelectorCfg
from ragplumber.embeddings import BowEmbedder
from ragplumber.ledger import build_answer_ledgers, build_gold_ledger
from ragplumber.replay import replay_frames, replay_run
from ragplumber.stats import PerQuestion, bootstrap_ci, paired_bootstrap, per_question


def _pq(values, kind="micro"):
    return PerQuestion(
        [f"q{i}" for i in range(len(values))], np.array(values, float), np.ones(len(values)), kind
    )


def test_identical_configs_interval_centres_on_zero():
    rng = np.random.default_rng(1)
    a = _pq(rng.integers(0, 2, 200))
    r = paired_bootstrap(a, a, n_boot=500, seed=3)
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0 and r["verdict"] == "within noise"


def test_fixed_seed_is_reproducible():
    rng = np.random.default_rng(2)
    a, b = _pq(rng.random(80)), _pq(rng.random(80))
    assert paired_bootstrap(a, b, 300, seed=9) == paired_bootstrap(a, b, 300, seed=9)


def test_clear_improvement_holds():
    a = _pq([0] * 50 + [1] * 50)
    b = _pq([1] * 100)
    r = paired_bootstrap(a, b, 500, seed=0)
    assert r["verdict"] == "holds" and r["lo"] > 0


def test_micro_vs_macro():
    df = pd.DataFrame({"qid": ["a", "a", "a", "b"], "x": [1, 1, 1, 0]})
    assert per_question(df, "x", "micro").value() == pytest.approx(0.75)
    assert per_question(df, "x", "macro").value() == pytest.approx(0.5)
    ci = bootstrap_ci(per_question(df, "x"), n_boot=200)
    assert ci["lo"] <= ci["value"] <= ci["hi"]


def test_paired_uses_overlap_only():
    a = PerQuestion(["x", "y"], np.array([1.0, 0.0]), np.ones(2))
    b = PerQuestion(["y", "z"], np.array([1.0, 1.0]), np.ones(2))
    r = paired_bootstrap(a, b, 100)
    assert r["n_questions"] == 1 and r["diff"] == 1.0


def test_replay_matches_and_compares(toy_run, verdicts):
    d = toy_run
    run, ds, key = d["run"], d["dataset"], d["key"]
    # q1 candidates are A#0, A#1, C#0: similarity k=3 now includes the dropped A#1
    rows = replay_run(
        run,
        ds,
        key,
        verdicts,
        SelectorCfg(type="similarity", k=3),
        BowEmbedder(),
        d["dir"] / "rp.jsonl",
        log=lambda *_: None,
    )
    assert rows["q1"]["final_support"] == [0, 1]
    base = {"gold": build_gold_ledger(ds, key, d["scores"]), "scores": d["scores"]}
    base["answer_claims"], _ = build_answer_ledgers(d["scores"], run)
    table = compare(base, replay_frames(rows, ds, key), n_boot=200)
    final = table.set_index("metric").loc["context_recall_final"]
    assert final["diff"] > 0
    assert set(table["scope"]) == {"retrieval"}  # replay has no answers
    assert "context_recall_final" in format_table(table)


def test_replay_picks_only_from_saved_candidates(toy_run, verdicts):
    rows = replay_run(
        toy_run["run"],
        toy_run["dataset"],
        toy_run["key"],
        verdicts,
        SelectorCfg(type="mmr", k=2),
        BowEmbedder(),
        toy_run["dir"] / "rp2.jsonl",
        log=lambda *_: None,
    )
    for qid, r in rows.items():
        cands = {c["chunk_id"] for c in toy_run["run"][qid]["candidates"]}
        assert len(r["final"]) == 2 and {c["chunk_id"] for c in r["final"]} <= cands


def test_cli_replay_and_compare(tmp_path):
    runner = CliRunner()
    d = tmp_path / "toy"
    runner.invoke(app, ["init-toy", str(d)])
    cfg = str(d / "toy.yaml")
    for cmd in (["keys", "build", "-c", cfg], ["run", "-c", cfg], ["score", "-c", cfg]):
        assert runner.invoke(app, cmd).exit_code == 0
    res = runner.invoke(app, ["replay", "-c", cfg, "--selector", "similarity:k=3", "--n-boot", "100"])
    assert res.exit_code == 0, res.output
    assert "context_recall_final" in res.output
    assert (d / "runs" / "toy__replay_similarity_k3" / "comparison.csv").exists()
    res = runner.invoke(app, ["compare", str(d / "runs" / "toy"), str(d / "runs" / "toy"), "--n-boot", "100"])
    assert res.exit_code == 0 and "within noise" in res.output
