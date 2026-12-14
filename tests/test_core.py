from __future__ import annotations

import pytest

from ragplumber import toy
from ragplumber.cache import VerdictCache, Verdicts
from ragplumber.config import Config, SelectorCfg, load_config
from ragplumber.data import load_dataset
from ragplumber.generate import generate_run
from ragplumber.io import read_jsonl, write_jsonl
from ragplumber.judges.base import parse_json, repair_backslashes
from ragplumber.judges.checks import heuristic_specificity, load_prompt
from ragplumber.judges.fake import FakeChecks
from ragplumber.text import is_refusal, n_sentences, split_sentences
from ragplumber.types import Question


def test_config_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "name: t\ndataset: d.jsonl\npipeline:\n  selector: {type: mmr, k: 5, lambda: 0.3}\n"
        "  personas: {engineering: Answer precisely.}\njudge: {provider: fake}\n"
    )
    cfg = load_config(p)
    assert cfg.pipeline.selector.lambda_ == 0.3
    assert cfg.run_dir == tmp_path / "runs" / "t"
    assert cfg.persona_prompt("engineering") == "Answer precisely."
    assert len(cfg.config_hash()) == 16
    with pytest.raises(ValueError):
        Config.model_validate({"name": "t", "dataset": "d", "counterfactual": {"stages": ["nope"]}})
    old = Config.model_validate(
        {"name": "t", "dataset": "d", "repair": {"sample": 4}}
    )  # the old key still loads
    assert old.counterfactual.sample == 4


def test_selector_spec():
    s = SelectorCfg.parse("mmr:k=8,lambda=0.3")
    assert (s.type, s.k, s.lambda_) == ("mmr", 8, 0.3)
    assert SelectorCfg.parse("similarity:k=5").label() == "similarity_k5"


def test_question_defaults_reference():
    q = Question("1", "q?", {"a": "x", "b": "y"})
    assert q.reference == "a" and q.reference_answer == "x"
    with pytest.raises(ValueError):
        Question("1", "q?", {})


def test_load_dataset_rejects_duplicates(tmp_path):
    write_jsonl(tmp_path / "d.jsonl", [{"qid": 1, "question": "q", "gold": {"e": "a"}}] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(tmp_path / "d.jsonl")


def test_text_helpers():
    assert split_sentences("Use e.g. BM25. Then rerank!\nDone") == ["Use e.g. BM25.", "Then rerank!", "Done"]
    assert n_sentences("") == 0
    assert is_refusal(
        "I don't know based on the available documents. Sorry",
        "I don't know based on the available documents.",
    )
    assert not is_refusal(
        "Yes. I don't know based on the available documents.",
        "I don't know based on the available documents.",
    )


def test_json_repair():
    assert parse_json('noise {"verdict": "yes"} tail') == {"verdict": "yes"}
    assert parse_json(r'{"text": "a \( \mathbf{A} \) b"}')["text"].startswith("a ")
    assert repair_backslashes(r"\\ \" \x") == r"\\ \" \\x"
    assert parse_json("no json") is None


def test_prompts_load():
    t = load_prompt("v1", "supports")
    assert "$claim" in t.template and "$text" in t.template


def test_fake_checks():
    f = FakeChecks()
    assert f.supports("LoRA freezes the pretrained weights.", "Here LoRA freezes all pretrained weights.")
    assert not f.supports("LoRA freezes the pretrained weights.", "LoRA trains the weights.")
    assert f.extract_claims("q", "One fact. Two facts.") == ["One fact.", "Two facts."]
    swapped = f.rewrite("number_swap", "Introduced in 1998.", "MMR was introduced in 1998.")
    assert "2005" in swapped
    assert heuristic_specificity("It is a promising approach.") == 1
    assert heuristic_specificity("RAG uses DPR with BART-large and 21M passages.") >= 4


def test_verdict_cache_hits(tmp_path):
    v = Verdicts(FakeChecks(), VerdictCache(tmp_path / "c.sqlite"))
    assert v.supports("a b c", "a b c d")
    assert v.supports("a b c", "a b c d")
    assert v.stats() == {"judge_calls": 1, "cache_hits": 1}
    v2 = Verdicts(FakeChecks(), VerdictCache(tmp_path / "c.sqlite"))  # a new process reuses the file
    v2.supports("a b c", "a b c d")
    assert v2.stats() == {"judge_calls": 0, "cache_hits": 1}


def test_cache_key_changes_with_prompt_version(tmp_path):
    c = VerdictCache(tmp_path / "c.sqlite")
    f = FakeChecks()
    Verdicts(f, c).supports("x y z", "x y z")
    f2 = FakeChecks()
    f2.prompt_version = "fake-v2"
    v = Verdicts(f2, c)
    v.supports("x y z", "x y z")
    assert v.calls == 1


def test_generate_is_resume_safe(tmp_path):
    write_jsonl(tmp_path / "d.jsonl", toy.dataset_rows())
    ds = load_dataset(tmp_path / "d.jsonl")
    pipe = toy.toy_pipeline()
    generate_run(pipe, ds, tmp_path / "run.jsonl", ["engineering"], qids=["q1"], log=lambda *_: None)
    generate_run(pipe, ds, tmp_path / "run.jsonl", ["engineering"], log=lambda *_: None)
    rows = read_jsonl(tmp_path / "run.jsonl")
    assert [r["qid"] for r in rows] == ["q1", "q2", "q3"]
    ids = {c["chunk_id"] for c in rows[0]["candidates"]}
    assert {c["chunk_id"] for c in rows[0]["final"]} <= ids


def test_toy_scores(toy_run):
    s = toy_run["scores"]
    g1 = s["q1"]["personas"]["engineering"]["gold"]
    assert (
        g1["cand_support"] == [0, 1] and g1["final_support"] == [0, None] and g1["answered"] == [True, False]
    )
    g3 = s["q3"]["personas"]["engineering"]["gold"]
    assert g3["final_support"] == [0, 2, None] and g3["answered"] == [True, False, False]
    q2 = s["q2"]["personas"]["engineering"]
    assert q2["correct"] == [True, False] and q2["supported"] == [True, True]  # the second claim is noise


def test_rescore_makes_no_judge_calls(toy_run, tmp_path):
    from ragplumber.score import score_run

    v = Verdicts(FakeChecks(), VerdictCache(toy_run["dir"] / "cache.sqlite"))
    score_run(
        toy_run["dir"] / "run.jsonl",
        toy_run["dataset"],
        toy_run["key"],
        v,
        tmp_path / "s2.jsonl",
        "I don't know",
        log=lambda *_: None,
    )
    assert v.calls == 0 and v.hits > 0
