from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from ragplumber.budget import estimate
from ragplumber.cli import app
from ragplumber.config import load_config
from ragplumber.corpus.chunking import split_text
from ragplumber.corpus.loaders import chunk_documents, load_folder
from ragplumber.corpus.qasper import prepare_qasper
from ragplumber.data import load_dataset
from ragplumber.embeddings import BowEmbedder
from ragplumber.evidence import evidence_found
from ragplumber.io import read_json, read_jsonl
from ragplumber.selectors import mmr
from ragplumber.store import InMemoryStore

runner = CliRunner()


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about retrieval." for i in range(200))
    chunks = split_text(text, size=300, overlap=60)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) > 10
    assert chunks[0][-30:].split()[-1] in chunks[1]  # some overlap carries over
    with pytest.raises(ValueError):
        split_text("x", 10, 10)


def test_folder_loader_and_chunk_ids(tmp_path):
    (tmp_path / "a.txt").write_text("First doc.\n\nSecond paragraph.")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("Other doc.")
    docs = load_folder(tmp_path)
    assert [d["doc_id"] for d in docs] == ["a.txt", "sub/b.md"]
    chunks = chunk_documents(docs, size=12, overlap=0)
    assert chunks[0].chunk_id == "a.txt#0" and chunks[1].index == 1


def test_store_search_and_neighbours():
    from ragplumber import toy

    store = InMemoryStore(toy.CHUNKS, BowEmbedder())
    assert store.search("LoRA injects low-rank matrices", 1)[0].chunk_id == "B#1"
    assert [c.chunk_id for c in store.neighbours(toy.CHUNKS[2])] == ["B#1"]


def test_mmr_prefers_diversity():
    import numpy as np

    q = np.array([1.0, 0.0])
    docs = np.array([[1.0, 0.0], [0.99, 0.141], [0.6, 0.8]])
    docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    assert mmr(q, docs, 2, lambda_mult=1.0) == [0, 1]  # pure relevance
    assert mmr(q, docs, 2, lambda_mult=0.3) == [0, 2]  # the near-duplicate is penalized


def test_evidence_found():
    chunks = [{"text": "We train BART on SQuAD and evaluate exact match."}]
    assert evidence_found(
        ["BART is trained on SQuAD", "A totally different paragraph about cats"], chunks
    ) == [True, False]


def _qasper_json(path):
    papers = {}
    for p in range(4):
        papers[f"P{p}"] = {
            "title": f"Paper {p}",
            "abstract": f"Abstract {p}.",
            "full_text": [{"section_name": "Intro", "paragraphs": [f"Paragraph {p} about models and data."]}],
            "qas": [
                {
                    "question": f"What does paper {p} propose?",
                    "question_id": f"Q{p}",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "free_form_answer": f"Paper {p} proposes a new retriever trained on many questions.",
                                "evidence": [f"Paragraph {p} about models and data."],
                            }
                        }
                    ],
                },
                {
                    "question": "Yes or no?",
                    "question_id": f"Y{p}",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "free_form_answer": "",
                                "yes_no": True,
                                "evidence": [],
                            }
                        }
                    ],
                },
            ],
        }
    path.write_text(json.dumps(papers))


def test_prepare_qasper(tmp_path):
    _qasper_json(tmp_path / "dev.json")
    docs, ds = prepare_qasper(tmp_path / "dev.json", tmp_path / "out", n=2, distractors=1, seed=1)
    rows = read_jsonl(ds)
    assert len(rows) == 2 and all(r["gold"]["engineering"] for r in rows)
    assert all(not r["qid"].startswith("Y") for r in rows)  # yes/no questions are skipped
    assert len(read_jsonl(docs)) == 3  # two papers with questions + one distractor
    assert load_dataset(ds)[rows[0]["qid"]].evidence


def test_cli_toy_end_to_end(tmp_path):
    d = tmp_path / "toy"
    assert runner.invoke(app, ["init-toy", str(d)]).exit_code == 0
    cfg = str(d / "toy.yaml")
    for cmd in (["keys", "build", "-c", cfg], ["probe", "-c", cfg], ["run", "-c", cfg], ["score", "-c", cfg]):
        res = runner.invoke(app, cmd)
        assert res.exit_code == 0, res.output
    summary = read_json(d / "runs" / "toy" / "summary.json")
    assert summary["labels"]["engineering"]["retrieved_not_used"] == 1
    assert (d / "runs" / "toy" / "gold_ledger.parquet").exists()
    manifest = read_json(d / "runs" / "toy" / "manifest.json")
    assert manifest["config_hash"] == load_config(d / "toy.yaml").config_hash()


def test_manifest_blocks_config_drift(tmp_path):
    d = tmp_path / "toy"
    runner.invoke(app, ["init-toy", str(d)])
    runner.invoke(app, ["run", "-c", str(d / "toy.yaml")])
    text = (d / "toy.yaml").read_text().replace("k: 3", "k: 2")
    (d / "toy.yaml").write_text(text)
    res = runner.invoke(app, ["run", "-c", str(d / "toy.yaml")])
    assert res.exit_code != 0 and "different config" in str(res.exception)


def test_dry_run_estimate(tmp_path):
    runner.invoke(app, ["init-toy", str(tmp_path)])
    cfg = load_config(tmp_path / "toy.yaml")
    est = estimate(cfg, load_dataset(tmp_path / "toy.jsonl"), None)
    assert est["questions_to_run"] == 3 and est["rag_llm_calls_run"] == 6
    res = runner.invoke(app, ["run", "-c", str(tmp_path / "toy.yaml"), "--dry-run"])
    assert '"rag_llm_calls_run": 6' in res.output
