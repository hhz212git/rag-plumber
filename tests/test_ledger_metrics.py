from __future__ import annotations

import pandas as pd
import pytest

from ragplumber.ledger import GOLD_LABELS, answer_label, build_answer_ledgers, build_gold_ledger, gold_label
from ragplumber.metrics import summarize
from ragplumber.probe import probe_key


@pytest.fixture
def ledgers(toy_run, toy_store, verdicts):
    cov = probe_key(
        toy_run["key"], toy_store, verdicts, 20, toy_run["dir"] / "coverage.json", log=lambda *_: None
    )
    gold = build_gold_ledger(toy_run["dataset"], toy_run["key"], toy_run["scores"], cov)
    ac, an = build_answer_ledgers(toy_run["scores"], toy_run["run"])
    return gold, ac, an, cov


@pytest.mark.parametrize(
    "verdicts_,label",
    [
        ((False, False, False, False), "missing_from_corpus"),
        ((True, False, False, False), "not_retrieved"),
        ((None, False, False, False), "not_retrieved"),
        ((True, True, False, False), "dropped_at_consolidation"),
        ((True, True, True, False), "retrieved_not_used"),
        ((True, True, True, True), "answered"),
        ((False, False, False, True), "answered_from_model"),
    ],
)
def test_gold_label_rules(verdicts_, label):
    assert gold_label(*verdicts_) == label


def test_answer_labels():
    assert [answer_label(a, b) for a, b in [(1, 1), (0, 1), (0, 0), (1, 0)]] == [
        "grounded",
        "noise",
        "hallucination",
        "self_knowledge",
    ]


def test_toy_labels(ledgers):
    gold = ledgers[0]
    eng = gold[gold.persona == "engineering"].set_index("claim_id")["label"].to_dict()
    assert eng == {
        "q1:engineering:0": "answered",
        "q1:engineering:1": "dropped_at_consolidation",
        "q2:engineering:0": "answered",
        "q2:engineering:1": "not_retrieved",
        "q3:engineering:0": "answered",
        "q3:engineering:1": "retrieved_not_used",
        "q3:engineering:2": "missing_from_corpus",
    }


def test_one_label_per_claim(ledgers):
    gold = ledgers[0]
    assert gold["label"].isin(GOLD_LABELS).all()
    assert gold.groupby("claim_id").size().max() == 1
    assert sum(len(v) for e in ledgers[3].values() for v in e.values()) == len(gold)


def test_funnel_invariant(ledgers):
    gold = ledgers[0]
    assert (gold["in_corpus"].astype(bool) >= gold["in_candidates"]).all()
    assert (gold["in_candidates"] >= gold["in_final"]).all()


def test_toy_metrics(ledgers, toy_run):
    gold, ac, an, _ = ledgers
    s = summarize(gold, ac, an, toy_run["scores"], {"marketing": (1, 2)})
    r = s["retrieval"]
    assert r["context_recall_at_k"] == pytest.approx(5 / 7, abs=1e-4)
    assert r["context_recall_final"] == pytest.approx(4 / 7, abs=1e-4)
    assert r["consolidation_loss"] == pytest.approx(1 / 7, abs=1e-4)
    assert r["missing_content_upper_bound"] == pytest.approx(1 / 7, abs=1e-4)
    assert r["probe_sensitivity"] == 1.0
    assert r["chunk_precision"] == pytest.approx((0.5 + 1 + 2 / 3) / 3, abs=1e-4)
    e = s["personas"]["engineering"]
    assert e["claim_recall"] == pytest.approx((0.5 + 0.5 + 1 / 3) / 3, abs=1e-4)  # macro
    assert e["claim_precision"] == pytest.approx((1 + 0.5 + 1) / 3, abs=1e-4)  # macro
    assert e["noise_rate"] == 0.25 and e["hallucination_rate"] == 0.0
    assert e["context_utilization"] == 0.75
    assert s["personas"]["marketing"]["length_compliance"] == 1.0
    assert s["labels"]["engineering"]["answered"] == 3


def test_ledger_without_probe(toy_run):
    gold = build_gold_ledger(toy_run["dataset"], toy_run["key"], toy_run["scores"], None)
    assert gold["in_corpus"].isna().sum() > 0
    s = summarize(gold, *build_answer_ledgers(toy_run["scores"], toy_run["run"]), toy_run["scores"])
    assert s["retrieval"]["missing_content_upper_bound"] is None


def test_empty_answer_claims_frame():
    ac, an = build_answer_ledgers({}, {})
    assert list(ac.columns)[:2] == ["qid", "persona"] and isinstance(an, pd.DataFrame)
