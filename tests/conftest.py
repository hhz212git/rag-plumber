from __future__ import annotations

import pytest

from ragplumber import toy
from ragplumber.cache import VerdictCache, Verdicts
from ragplumber.data import build_answer_key, load_dataset
from ragplumber.embeddings import BowEmbedder
from ragplumber.generate import generate_run
from ragplumber.io import write_jsonl
from ragplumber.judges.fake import FakeChecks
from ragplumber.score import score_run
from ragplumber.store import InMemoryStore

REFUSAL = "I don't know based on the available documents."


def _quiet(*_a, **_k):
    pass


@pytest.fixture
def verdicts(tmp_path):
    return Verdicts(FakeChecks(), VerdictCache(tmp_path / "cache.sqlite"))


@pytest.fixture
def toy_store():
    return InMemoryStore(toy.CHUNKS, BowEmbedder())


@pytest.fixture
def toy_run(tmp_path, verdicts):
    """Generate, key and score the toy dataset. Returns a dict of everything later steps need."""
    write_jsonl(tmp_path / "toy.jsonl", toy.dataset_rows())
    dataset = load_dataset(tmp_path / "toy.jsonl")
    key = build_answer_key(dataset, verdicts, tmp_path / "key.json", log=_quiet)
    pipe = toy.toy_pipeline()
    run = generate_run(pipe, dataset, tmp_path / "run.jsonl", toy.PERSONAS, candidates_k=20, log=_quiet)
    scores = score_run(
        tmp_path / "run.jsonl", dataset, key, verdicts, tmp_path / "scores.jsonl", REFUSAL, log=_quiet
    )
    return {"dir": tmp_path, "dataset": dataset, "key": key, "run": run, "scores": scores, "pipeline": pipe}
