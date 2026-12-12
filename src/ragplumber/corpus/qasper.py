"""Prepare a seeded Qasper sample: a document file and a dataset file.

Qasper (Dasigi et al., 2021) is CC BY 4.0: https://huggingface.co/datasets/allenai/qasper
Use the original release JSON (``qasper-dev-v0.3.json`` from the train/dev tarball linked on the dataset page).

Only questions with a free-form answer of at least ``min_words`` words are kept, because yes/no and one-span
answers yield too few gold claims to diagnose anything.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..io import write_jsonl


def paper_text(paper: dict) -> str:
    parts = [paper.get("title", ""), paper.get("abstract", "")]
    for section in paper.get("full_text", []):
        name = section.get("section_name") or ""
        paras = [p for p in section.get("paragraphs", []) if p and p.strip()]
        if paras:
            parts.append((name + "\n" if name else "") + "\n\n".join(paras))
    return "\n\n".join(p for p in parts if p)


def _free_form(qa: dict, min_words: int) -> tuple[str, list[str]] | None:
    for ann in qa.get("answers", []):
        a = ann.get("answer", ann)
        text = (a.get("free_form_answer") or "").strip()
        if not a.get("unanswerable") and len(text.split()) >= min_words:
            return text, [e for e in a.get("evidence", []) if e and not e.startswith("FLOAT SELECTED")]
    return None


def prepare_qasper(
    source_json: str | Path,
    out_dir: str | Path,
    n: int = 100,
    seed: int = 267,
    distractors: int = 50,
    min_words: int = 8,
    persona: str = "engineering",
) -> tuple[Path, Path]:
    """Write ``docs.jsonl`` and ``qasper_<n>.jsonl``; returns their paths."""
    papers: dict = json.loads(Path(source_json).read_text(encoding="utf-8"))
    pool = []
    for pid, paper in papers.items():
        for qa in paper.get("qas", []):
            ff = _free_form(qa, min_words)
            if ff:
                pool.append((pid, qa.get("question_id", f"{pid}-{len(pool)}"), qa["question"], *ff))
    if not pool:
        raise ValueError("no free-form questions found; is this the Qasper release JSON?")
    rng = random.Random(seed)
    picked = rng.sample(pool, min(n, len(pool)))
    used = {p[0] for p in picked}
    others = sorted(set(papers) - used)
    used |= set(rng.sample(others, min(distractors, len(others))))

    out = Path(out_dir)
    docs_path, ds_path = out / "docs.jsonl", out / f"qasper_{len(picked)}.jsonl"
    write_jsonl(
        docs_path,
        ({"doc_id": pid, "text": paper_text(papers[pid]), "source": "Qasper"} for pid in sorted(used)),
    )
    write_jsonl(
        ds_path,
        (
            {
                "qid": qid,
                "question": q,
                "gold": {persona: ans},
                "reference": persona,
                "evidence": ev,
                "doc_id": pid,
            }
            for pid, qid, q, ans, ev in picked
        ),
    )
    return docs_path, ds_path
