from __future__ import annotations

import csv

import pandas as pd
import pytest
from typer.testing import CliRunner

from ragplumber.cli import app
from ragplumber.io import read_json
from ragplumber.ledger import build_answer_ledgers, build_gold_ledger
from ragplumber.report import answer_2x2, build_report, failure_table, funnel_table, pipeline_view
from ragplumber.validate_judge import (
    TESTS,
    build_suite,
    cohen_kappa,
    export_spot_check,
    flag_vague,
    import_spot_check,
    report_card,
    run_suite,
    sample_claims,
    spot_check_items,
)


def test_suite_and_card(toy_run, verdicts):
    claims = sample_claims(toy_run["dataset"], toy_run["key"], 4, seed=0)
    assert claims == sample_claims(toy_run["dataset"], toy_run["key"], 4, seed=0)
    results = run_suite(build_suite(claims, verdicts), verdicts)
    assert len(results) == len(claims) * len(TESTS)
    card = report_card(results, threshold=0.9)
    assert card["per_test"]["identical"]["accuracy"] == 1.0
    assert card["per_test"]["tangent"]["accuracy"] == 1.0
    # the rule-based fake judge ignores "not", so the card catches it
    assert card["per_test"]["negation"]["accuracy"] == 0.0
    assert any(w.startswith("negation") for w in card["warnings"])
    # claims with no number skip the number-swap test rather than pass it
    nums = [r for r in results if r["test"] == "number_swap"]
    assert all((r["text"] is None) == (not any(ch.isdigit() for ch in r["claim"])) for r in nums)


def test_vague_claim_warning():
    rows = [
        {
            "claim_id": f"c{i}",
            "test": "tangent",
            "claim": "x",
            "text": "t",
            "expected": False,
            "specificity": s,
            "verdict": v,
            "correct": not v,
        }
        for i, (s, v) in enumerate([(1, True), (2, False), (5, False), (4, False)])
    ]
    card = report_card(rows)
    assert card["tangent_by_specificity"]["vague (1-2)"]["accuracy"] == 0.5
    assert any("vague claims" in w for w in card["warnings"])


def test_flag_vague_keeps_human_flags(toy_run, verdicts):
    key = {q: {**e, "flags": {p: list(f) for p, f in e["flags"].items()}} for q, e in toy_run["key"].items()}
    key["q1"]["flags"]["engineering"][0] = "checked by hand"
    key, n = flag_vague(key, verdicts)
    assert key["q1"]["flags"]["engineering"][0] == "checked by hand"
    assert n == sum(f == "vague" for e in key.values() for fs in e["flags"].values() for f in fs)


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohen_kappa([], []) is None


def test_spot_check_roundtrip(toy_run, verdicts, tmp_path):
    rows = spot_check_items(toy_run["run"], toy_run["key"], verdicts, 5, seed=1)
    path = export_spot_check(rows, tmp_path / "spot.csv")
    with path.open() as f:
        labelled = list(csv.DictReader(f))
    for i, r in enumerate(labelled):
        r["human_label"] = r["judge_verdict"] if i else ("no" if r["judge_verdict"] == "yes" else "yes")
    labelled[-1]["human_label"] = ""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=labelled[0].keys())
        w.writeheader()
        w.writerows(labelled)
    res = import_spot_check(path)
    assert res["n_labelled"] == len(rows) - 1 and res["n_unlabelled"] == 1
    assert res["agreement"] == pytest.approx((len(rows) - 2) / (len(rows) - 1), abs=1e-4)


@pytest.fixture
def ledgers(toy_run, toy_store, verdicts):
    from ragplumber.probe import probe_key

    cov = probe_key(toy_run["key"], toy_store, verdicts, 20, toy_run["dir"] / "cov.json", log=lambda *_: None)
    gold = build_gold_ledger(toy_run["dataset"], toy_run["key"], toy_run["scores"], cov)
    ac, _ = build_answer_ledgers(toy_run["scores"], toy_run["run"])
    return gold, ac


def test_funnel_and_failure_tables(ledgers):
    gold, ac = ledgers
    f = funnel_table(
        gold,
        {
            "dropped_at_consolidation": {
                "n_questions": 1,
                "net_recovery": {"diff": 0.5, "lo": -0.2, "hi": 1.0},
            }
        },
    )
    assert f.attrs["n_claims"] == 7 and list(f["claims_lost"]) == [1, 1, 1, 1]
    row = f.set_index("stage").loc["dropped_at_consolidation"]
    assert row.share_recovered == pytest.approx(0.5 / 7)
    assert row.recovered_lo == 0.0  # a negative bound is clipped: nothing recovers fewer than zero claims
    assert pd.isna(f.set_index("stage").loc["not_retrieved", "share_recovered"])
    t = failure_table(gold.assign(causes=""))
    assert t[t.persona == "engineering"]["claims"].sum() == 7
    assert set(t["failure_point"]) >= {"FP1 Missing content", "FP3 Not in context (consolidation)"}
    two = answer_2x2(ac)["engineering"]
    assert int(two.to_numpy().sum()) == len(ac[ac.persona == "engineering"])


def test_pipeline_view(ledgers):
    gold, _ = ledgers
    config = {
        "corpus": {"chunking": {"size": 400, "overlap": 50}},
        "pipeline": {
            "embedding": "a-very-long-embedding-model-name-v2",
            "candidates_k": 20,
            "selector": {"type": "mmr", "k": 5, "lambda_": 0.7},
            "llm": {"model": "reader-1"},
        },
    }
    v = pipeline_view(gold, {q: f"question {q}" for q in gold["qid"]}, config)
    c = v["counts"][v["default"]]
    lost = ["missing_from_corpus", "not_retrieved", "dropped_at_consolidation", "retrieved_not_used"]
    assert c["total"] == c["lost"] + c["in_answer"] and c["lost"] == sum(c[k] for k in lost)
    assert c["total"] == int(gold["is_reference"].sum())  # the default view is the reference answers
    assert (
        v["captions"]["consolidator"] == "MMR, λ 0.7, top 5" and v["captions"]["final"] == "Top 5 in context"
    )
    assert v["captions"]["chunker"] == "400 chars, 50 overlap" and len(v["captions"]["retriever"]) <= 21
    assert "top 20" in v["failure_points"]["not_retrieved"]["definition"]
    assert {x["label"] for x in v["claims"]} <= set(lost) | {"answered_from_model"}
    assert set(v["questions"]) == {x["qid"] for x in v["claims"]}
    assert pipeline_view(gold, {}, None)["captions"]["reader"] == ""  # no config: blank captions, no error


def test_cli_judge_check_and_report(tmp_path):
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
        assert runner.invoke(app, cmd).exit_code == 0
    assert runner.invoke(app, ["counterfactual", "-c", cfg, "--n-boot", "100"]).exit_code == 0
    res = runner.invoke(app, ["judge-check", "-c", cfg, "--n", "6"])
    assert res.exit_code == 0, res.output
    assert "WARNING: negation" in res.output
    run_dir = d / "runs" / "toy"
    assert read_json(run_dir / "judge_card.json")["n_claims"] == 6
    res = runner.invoke(app, ["report", str(run_dir), str(run_dir), "--n-boot", "100"])
    assert res.exit_code == 0, res.output
    page = (run_dir / "report.html").read_text()
    assert (
        'class="pd-svg"' in page
        and "Counterfactual Test: What if each stage worked?" in page
        and "ceiling if fixed" in page
        and "Judge report card" in page
    )
    assert page.index("<h3>Questions</h3>") < page.index(
        "<h3>Where gold claims are lost</h3>"
    )  # questions lead each run
    order = [
        page.index(f'id="{t}-1"') for t in ("pipeline", "counterfactual", "metrics")
    ]  # three tabs per run
    assert order == sorted(order) and page.count('role="tab"') == page.count('role="tabpanel"') == 6
    assert order[0] < page.index("<h3>Questions</h3>") < page.index('class="pd-svg"') < order[1]
    assert order[1] < page.index('<section class="cf"') < order[2] < page.index("<h3>Failure table</h3>")
    assert 'id="cf-1"' in page and 'id="cf-2"' in page
    assert page.count('class="pd-json"') == 2 and 'id="pd-arrow-2"' in page  # one diagram per run, unique ids
    assert 'id="q-1-' in page  # the diagram links to questions
    assert (
        "Wrong format" not in page and "Incorrect specificity" not in page
    )  # unmeasured points are left out
    assert "toy vs toy" in page and "within noise" in page  # a run compared with itself changes nothing
    assert "<script src" not in page and "http" not in page.split("<body>")[1]  # opens offline
    assert not (run_dir / "figures").exists() and "data:image" not in page  # one HTML file, no embedded chart


def test_build_report_without_counterfactual(toy_run, ledgers, tmp_path):
    from ragplumber.io import write_json
    from ragplumber.metrics import summarize
    from ragplumber.runs import RunFiles

    gold, ac = ledgers
    files = RunFiles(toy_run["dir"])
    _, answers = build_answer_ledgers(toy_run["scores"], toy_run["run"])
    gold.to_parquet(files.gold_ledger)
    ac.to_parquet(files.answer_ledger)
    answers.to_parquet(files.answers)
    write_json(files.summary, summarize(gold, ac, answers, toy_run["scores"]))
    page = build_report([toy_run["dir"]], tmp_path / "r.html", n_boot=50).read_text()
    assert (
        '<section class="cf"' not in page  # no counterfactual results without the test, and the tab says so
        and "No results yet." in page
        and "Failure table" in page
    )


def _cf_fixture(n_questions: int):
    """n questions, each losing one claim at consolidation (always recovered with the evidence, never by the
    rerun), one at the retriever (never recovered) and one at the reader (tested by older runs, now ignored), plus
    one answered claim; engineering is the reference."""
    gold, rows = [], []
    for i in range(n_questions):
        q = f"q{i}"
        for j, (label, back) in enumerate(
            [
                ("dropped_at_consolidation", True),
                ("not_retrieved", False),
                ("retrieved_not_used", False),
                ("answered", None),
            ]
        ):
            for persona in ("engineering", "marketing"):
                gold.append(
                    {
                        "qid": q,
                        "persona": persona,
                        "is_reference": persona == "engineering",
                        "claim": f"{q} claim {j}",
                        "claim_id": f"{q}:{persona}:{j}",
                        "label": label,
                        "answered": label == "answered",
                        "causes": "",
                    }
                )
            if back is not None:
                for arm, covered in (
                    ("repair", back),
                    ("rerun", False),
                    ("placebo", False),
                ):  # old arm name on purpose
                    rows.append(
                        {
                            "qid": q,
                            "persona": "engineering",
                            "stage": label,
                            "arm": arm,
                            "target": [{"claim_id": f"{q}:engineering:{j}", "covered": covered}],
                            "was_covered": [],
                        }
                    )
    return pd.DataFrame(gold), rows


def test_pipeline_view_counterfactual_results():
    gold, rows = _cf_fixture(6)
    v = pipeline_view(gold, {}, {"counterfactual": {"seed": 0}}, rows)
    res = v["counterfactual"][v["default"]]
    assert res["dropped_at_consolidation"]["verdict"] == "confirmed"
    assert res["not_retrieved"]["verdict"] == "not_confirmed"
    assert "retrieved_not_used" not in res  # the reader isn't tested; older runs' records are ignored
    cons = res["dropped_at_consolidation"]
    assert cons["questions"] == 6 and cons["now"] == 0.25 and cons["ceiling"] == 0.5
    eng = [c for c in v["claims"] if c["persona"] == "engineering"]
    assert {c["label"]: (c["cf"] or {}).get("with") for c in eng} == {
        "dropped_at_consolidation": True,
        "not_retrieved": False,
        "retrieved_not_used": None,
    }
    lost = {c["label"]: c["cf"]["lost_at"] for c in eng if c["cf"]}
    assert lost == {
        "dropped_at_consolidation": None,
        "not_retrieved": "reader",
    }  # older rows: lost at the reader
    assert all(c["cf"] is None for c in v["claims"] if c["persona"] == "marketing")  # marketing wasn't tested
    assert v["counterfactual"]["p:marketing"] == {}

    few = pipeline_view(*_cf_fixture(2)[:1], {}, None, _cf_fixture(2)[1])
    assert {r["verdict"] for r in few["counterfactual"][few["default"]].values()} == {"too_few"}
    none = pipeline_view(gold, {}, None)
    assert all(c["cf"] is None for c in none["claims"]) and none["counterfactual"][none["default"]] == {}


def test_metrics_view(toy_run, ledgers, tmp_path):
    """The metrics section agrees with the summary, its intervals contain the values, and the parts of each persona's
    answers add up."""
    from ragplumber.io import write_json
    from ragplumber.metrics import summarize
    from ragplumber.report.metrics_view import metrics_view
    from ragplumber.runs import RunFiles, load_ledgers

    gold, ac = ledgers
    files = RunFiles(toy_run["dir"])
    _, answers = build_answer_ledgers(toy_run["scores"], toy_run["run"])
    gold.to_parquet(files.gold_ledger)
    ac.to_parquet(files.answer_ledger)
    answers.to_parquet(files.answers)
    ranges = {"engineering": (1, 5), "marketing": (1, 1)}
    summary = summarize(gold, ac, answers, toy_run["scores"], ranges)
    write_json(files.summary, summary)
    led = load_ledgers(toy_run["dir"])
    views = [
        {"id": "p:engineering", "label": "Engineering (reference)"},
        {"id": "p:marketing", "label": "Marketing"},
    ]
    cfg = {"pipeline": {"candidates_k": 20, "selector": {"k": 3}, "sentence_range": ranges}}
    m = metrics_view(led, views, cfg, n_boot=200)

    assert [p["id"] for p in m["personas"]] == ["engineering", "marketing"]
    rows = {r["key"]: r for g in m["groups"] for r in g["rows"]}
    assert set(rows) == {
        "claim_recall",
        "context_utilization",
        "claim_precision",
        "hallucination_rate",
        "length_compliance",
        "refusal_rate",
    }
    for key, r in rows.items():
        for p, v in r["values"].items():
            assert v["value"] == summary["personas"][p][key]
            if v["value"] is not None and v["lo"] is not None:
                assert v["lo"] - 1e-9 <= v["value"] <= v["hi"] + 1e-9
    assert rows["hallucination_rate"]["better"] == "lower"
    assert [r["label"] for r in m["retrieval"]] == [
        "Context recall, top 20",
        "Context recall, top 3",
        "Chunk precision",
    ]
    for p, c in m["composition"].items():
        assert sum(s["n"] for s in c["parts"]) == c["n"] == int((ac["persona"] == p).sum())
        assert abs(sum(s["share"] for s in c["parts"]) - 1) < 1e-9 if c["n"] else not c["parts"]

    page = build_report([toy_run["dir"]], tmp_path / "r.html", n_boot=50).read_text()
    assert "Metrics: how good are the answers?" in page and "What the answers are made of" in page
    assert "Answer claims, as counts" in page and "<h3>Answer claims</h3>" not in page
