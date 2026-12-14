"""Run directories: file layout, manifest, and turning saved verdicts into ledgers and a summary."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__
from .config import Config
from .data import load_answer_key, load_dataset
from .evidence import evidence_recall
from .io import by_qid, read_json, read_jsonl, write_json
from .ledger import build_answer_ledgers, build_gold_ledger
from .metrics import summarize


@dataclass
class RunFiles:
    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    def __getattr__(self, name: str) -> Path:
        names = {
            "run": "run.jsonl",
            "scores": "scores.jsonl",
            "coverage": "coverage.json",
            "manifest": "manifest.json",
            "gold_ledger": "gold_ledger.parquet",
            "answer_ledger": "answer_ledger.parquet",
            "answers": "answers.parquet",
            "summary": "summary.json",
            "causes": "causes.csv",
            "counterfactual": "counterfactual.jsonl",
            "counterfactual_ledger": "counterfactual_ledger.parquet",
            "counterfactual_summary": "counterfactual_summary.json",
        }
        if name not in names:
            raise AttributeError(name)
        path = self.root / names[name]
        old = self.root / names[name].replace("counterfactual", "repair")  # runs made before the rename
        return old if name.startswith("counterfactual") and not path.exists() and old.exists() else path


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def write_manifest(cfg: Config) -> None:
    files = RunFiles(cfg.run_dir)
    manifest = read_json(files.manifest, default={}) or {}
    if manifest.get("config_hash") not in (None, cfg.config_hash()):
        raise RuntimeError(
            f"{cfg.run_dir} was created with a different config (hash {manifest['config_hash']}); "
            "use a new config name so results never drift from settings"
        )
    manifest.update(
        {
            "config_hash": cfg.config_hash(),
            "config": cfg.model_dump(mode="json", exclude={"base_dir"}),
            "ragplumber_version": __version__,
            "python": platform.python_version(),
            "git_sha": _git_sha(),
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    write_json(files.manifest, manifest)


def load_artifacts(cfg: Config) -> dict:
    files = RunFiles(cfg.run_dir)
    return {
        "dataset": load_dataset(cfg.path(cfg.dataset)),
        "key": load_answer_key(cfg.key_path),
        "run": by_qid(read_jsonl(files.run)),
        "scores": by_qid(read_jsonl(files.scores)),
        "coverage": read_json(files.coverage),
    }


def build_ledgers(cfg: Config, log=print) -> dict:
    """Ledgers and summary from saved verdicts; no model calls."""
    a = load_artifacts(cfg)
    if not a["scores"]:
        raise RuntimeError(f"no scores in {cfg.run_dir}; run `ragplumber score` first")
    files = RunFiles(cfg.run_dir)
    gold = build_gold_ledger(a["dataset"], a["key"], a["scores"], a["coverage"])
    answer_claims, answers = build_answer_ledgers(a["scores"], a["run"])
    summary = summarize(gold, answer_claims, answers, a["scores"], cfg.pipeline.sentence_range)
    summary["retrieval"].update(evidence_recall({q: a["run"][q] for q in a["scores"]}, a["dataset"]))
    summary["config"] = cfg.name
    gold.to_parquet(files.gold_ledger, index=False)
    answer_claims.to_parquet(files.answer_ledger, index=False)
    answers.to_parquet(files.answers, index=False)
    write_json(files.summary, summary)
    log(f"ledgers and summary written to {cfg.run_dir}")
    return {"gold": gold, "answer_claims": answer_claims, "answers": answers, "summary": summary, **a}


def load_ledgers(run_dir: str | Path) -> dict:
    files = RunFiles(run_dir)
    if not files.gold_ledger.exists():
        raise FileNotFoundError(f"no ledgers in {run_dir}; run `ragplumber score` first")
    return {
        "gold": pd.read_parquet(files.gold_ledger),
        "answer_claims": pd.read_parquet(files.answer_ledger),
        "answers": pd.read_parquet(files.answers),
        "summary": read_json(files.summary),
        "scores": by_qid(read_jsonl(files.scores)),
        "run": by_qid(read_jsonl(files.run)),
        "manifest": read_json(files.manifest, default={}),
    }
