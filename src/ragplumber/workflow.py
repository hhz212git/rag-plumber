"""The evaluation workflow as named steps with progress, shared by the CLI and the local UI.

Each step is resume-safe: work already saved in the run directory is counted as done and skipped. A step reports a
total and ticks as items finish, so a caller can draw a progress bar; ``Progress.check`` lets a caller cancel
between items.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import Config


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    description: str
    unit: str  # what the progress counts; "" when the step has no meaningful count


STEPS: tuple[Step, ...] = (
    Step(
        "keys",
        "Extract gold claims",
        "The judge splits each gold answer into short, checkable claims.",
        "questions",
    ),
    Step(
        "probe", "Search the corpus", "Every gold claim is searched for across the whole corpus.", "questions"
    ),
    Step(
        "run",
        "Retrieve and answer",
        "Your RAG pipeline retrieves chunks and answers once per persona.",
        "questions",
    ),
    Step(
        "score",
        "Judge the answers",
        "Each claim is checked against the candidates, final chunks and answers.",
        "questions",
    ),
    Step(
        "causes",
        "Find causes",
        "Each lost claim gets a likely cause, such as a rank cutoff or mid-context.",
        "",
    ),
    Step(
        "counterfactual",
        "Counterfactual test",
        "Missing evidence is put back and the question asked again, to check each diagnosis.",
        "answers",
    ),
    Step(
        "judge_check",
        "Judge report card",
        "Six perturbation tests check that the judge can be trusted on this data.",
        "",
    ),
    Step(
        "report",
        "Build the dashboard",
        "Where claims are lost, counterfactual test results, failure table and the per-question view.",
        "",
    ),
)
STEP_IDS = tuple(s.id for s in STEPS)
OPTIONAL = {"counterfactual", "judge_check"}


def _n(count: int, noun: str) -> str:
    """'1 question', '2 questions'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


class Cancelled(Exception):
    pass


@dataclass
class Progress:
    """Receives progress events. Subclass it, or pass callbacks, to show them somewhere."""

    on_event: Callable[[dict], None] = lambda e: None
    cancel_requested: Callable[[], bool] = lambda: False
    current: str | None = None
    _patterns: dict[str, re.Pattern] = field(default_factory=dict)

    def check(self) -> None:
        if self.cancel_requested():
            raise Cancelled()

    def start(self, step: str, total: int | None, done: int = 0) -> None:
        self.current = step
        self.on_event({"type": "start", "step": step, "total": total, "done": done, "t": time.time()})

    def tick(self, step: str, message: str = "") -> None:
        self.on_event({"type": "tick", "step": step, "message": message, "t": time.time()})

    def log(self, message: str) -> None:
        self.on_event({"type": "log", "step": self.current, "message": str(message), "t": time.time()})

    def finish(self, step: str, message: str = "") -> None:
        self.on_event({"type": "finish", "step": step, "message": message, "t": time.time()})

    def logger(self, step: str, item: str | None = None) -> Callable[[str], None]:
        """A ``log`` callback for library functions: forwards lines, ticks on lines matching ``item``, and checks
        for cancellation between items."""
        pattern = re.compile(item) if item else None

        def _log(message) -> None:
            self.log(message)
            if pattern and pattern.search(str(message)):
                self.tick(step, str(message))
            self.check()

        return _log


# --- the steps ----------------------------------------------------------------------------------------------------


def step_keys(cfg: Config, progress: Progress) -> dict:
    from .data import build_answer_key, load_dataset
    from .factory import build_verdicts
    from .io import read_json

    ds = load_dataset(cfg.path(cfg.dataset))
    key = read_json(cfg.key_path) or {}
    done = sum(
        1 for qid, q in ds.items() if qid in key and all(key[qid]["claims"].get(p) for p in q.personas)
    )
    progress.start("keys", len(ds), done)
    v = build_verdicts(cfg)
    key = build_answer_key(ds, v, cfg.key_path, log=progress.logger("keys", r"gold claims$"))
    n = sum(len(c) for e in key.values() for c in e["claims"].values())
    progress.finish("keys", f"{_n(n, 'gold claim')} from {_n(len(key), 'question')}")
    return key


def step_probe(cfg: Config, progress: Progress) -> dict:
    from .data import load_answer_key
    from .factory import build_store, build_verdicts
    from .io import read_json
    from .probe import probe_key
    from .runs import RunFiles

    key = load_answer_key(cfg.key_path)
    path = RunFiles(cfg.run_dir).coverage
    done = len(set(read_json(path) or {}) & set(key))
    progress.start("probe", len(key), done)
    progress.log("loading the corpus and embeddings")
    store = build_store(cfg)
    coverage = probe_key(
        key, store, build_verdicts(cfg), cfg.probe.k, path, log=progress.logger("probe", r"found in corpus$")
    )
    found = sum(r["found"] for e in coverage.values() for rs in e.values() for r in rs)
    total = sum(len(rs) for e in coverage.values() for rs in e.values())
    progress.finish("probe", f"{found} of {_n(total, 'gold claim')} found in the corpus")
    return coverage


def step_run(cfg: Config, progress: Progress, limit: int = 0) -> list[dict]:
    from .data import load_dataset
    from .factory import build_pipeline
    from .generate import generate_run
    from .io import read_jsonl
    from .runs import RunFiles, write_manifest

    ds = load_dataset(cfg.path(cfg.dataset))
    qids = list(ds)[:limit] if limit else list(ds)
    files = RunFiles(cfg.run_dir)
    write_manifest(cfg)
    done = len({r["qid"] for r in read_jsonl(files.run)} & set(qids))
    progress.start("run", len(qids), done)
    personas = list(cfg.pipeline.personas) or sorted({p for q in ds.values() for p in q.personas})
    progress.log("loading the pipeline")
    rows = generate_run(
        build_pipeline(cfg),
        ds,
        files.run,
        personas,
        cfg.pipeline.candidates_k,
        qids,
        log=progress.logger("run", r"^question \S+ answered$"),
    )
    progress.finish("run", f"{_n(len(rows), 'question')} answered")
    return rows


def step_score(cfg: Config, progress: Progress) -> dict:
    from .data import load_answer_key, load_dataset
    from .factory import build_verdicts
    from .io import read_jsonl
    from .runs import RunFiles, build_ledgers
    from .score import score_run

    files = RunFiles(cfg.run_dir)
    run_qids = {r["qid"] for r in read_jsonl(files.run)}
    done = len({r["qid"] for r in read_jsonl(files.scores)} & run_qids)
    progress.start("score", len(run_qids), done)
    v = build_verdicts(cfg)
    score_run(
        files.run,
        load_dataset(cfg.path(cfg.dataset)),
        load_answer_key(cfg.key_path),
        v,
        files.scores,
        cfg.pipeline.refusal,
        log=progress.logger("score", r" scored \("),
    )
    progress.log(f"judge: {v.stats()}")
    out = build_ledgers(cfg, log=progress.log)
    progress.finish("score", "ledgers and summary written")
    return out


def step_causes(cfg: Config, progress: Progress):
    from .causes import assign_causes, cause_table
    from .factory import build_store, build_verdicts
    from .runs import RunFiles, build_ledgers

    progress.start("causes", None)
    led = build_ledgers(cfg, log=lambda *_: None)
    gold = assign_causes(
        led["gold"],
        led["dataset"],
        led["run"],
        led["scores"],
        led["coverage"],
        build_store(cfg),
        build_verdicts(cfg),
        cfg.causes,
        cfg.pipeline.candidates_k,
        cfg.pipeline.sentence_range,
        cfg.probe.k,
    )
    files = RunFiles(cfg.run_dir)
    gold.to_parquet(files.gold_ledger, index=False)
    table = cause_table(gold)
    table.to_csv(files.causes, index=False)
    lost = int((gold["causes"] != "").sum())
    progress.finish("causes", f"causes for {_n(lost, 'lost claim')}")
    return table


def counterfactual_plan(cfg: Config, sample: int = 0) -> dict:
    """Questions per stage the counterfactual test will sample, and the most reader calls it can make."""
    import pandas as pd

    from .counterfactual import sample_questions
    from .runs import RunFiles, load_artifacts

    a = load_artifacts(cfg)
    gold = pd.read_parquet(RunFiles(cfg.run_dir).gold_ledger)
    cf = cfg.counterfactual
    n = sample or cf.sample
    personas = {q: (cf.personas or [a["dataset"][q].reference]) for q in a["scores"]}
    plan = {s: len(sample_questions(gold, s, personas, n, cf.seed, cf.synthetic_chunks)) for s in cf.stages}
    arms = ("counterfactual", *cf.controls)
    per_q = max(1, len(cf.personas or [1]))
    return {
        "questions_per_stage": plan,
        "arms": list(arms),
        "rag_llm_calls_max": sum(plan.values()) * len(arms) * per_q,
    }


def step_counterfactual(cfg: Config, progress: Progress, sample: int = 0, n_boot: int = 2000) -> dict:
    import pandas as pd

    from .counterfactual import counterfactual_ledger, counterfactual_summary, run_counterfactual, stale
    from .factory import build_pipeline, build_store, build_verdicts
    from .io import read_jsonl, write_json
    from .runs import RunFiles, load_artifacts

    files = RunFiles(cfg.run_dir)
    cf = cfg.counterfactual
    plan = counterfactual_plan(cfg, sample)
    done = sum(r["stage"] in cf.stages and not stale(r) for r in read_jsonl(files.counterfactual))
    progress.start("counterfactual", max(plan["rag_llm_calls_max"], done), done)
    a = load_artifacts(cfg)
    gold = pd.read_parquet(files.gold_ledger)
    store = build_store(cfg)
    rows = run_counterfactual(
        build_pipeline(cfg, store),
        gold,
        a["dataset"],
        a["run"],
        a["scores"],
        a["key"],
        a["coverage"],
        build_verdicts(cfg),
        cf.stages,
        sample or cf.sample,
        cf.seed,
        tuple(plan["arms"]),
        cf.personas,
        files.counterfactual,
        log=progress.logger("counterfactual", r"^tested "),
        store=store,
        probe_k=cfg.probe.k,
        synthetic=cf.synthetic_chunks,
    )
    ledger = counterfactual_ledger(rows)
    ledger.to_parquet(files.counterfactual_ledger, index=False)
    summary = counterfactual_summary(ledger, gold, n_boot=n_boot, seed=cf.seed)
    write_json(files.counterfactual_summary, summary)
    progress.finish("counterfactual", f"{_n(len(rows), 'answer')} across {_n(len(summary), 'stage')}")
    return summary


def step_judge_check(cfg: Config, progress: Progress, n: int = 25, seed: int = 0) -> dict:
    from .data import load_answer_key, load_dataset
    from .factory import build_verdicts
    from .validate_judge import judge_check

    progress.start("judge_check", None)
    card = judge_check(
        load_dataset(cfg.path(cfg.dataset)),
        load_answer_key(cfg.key_path),
        build_verdicts(cfg),
        cfg.run_dir,
        n=n,
        seed=seed,
    )
    warn = len(card["warnings"])
    progress.finish(
        "judge_check", f"{card['n_claims']} claims tested; {warn} warning{'s' if warn != 1 else ''}"
    )
    return card


def step_report(cfg: Config, progress: Progress, n_boot: int = 2000):
    from .report import build_report

    progress.start("report", None)
    path = build_report([cfg.run_dir], cfg.run_dir / "report.html", n_boot=n_boot)
    progress.log(f"report written to {path}")
    progress.finish("report", f"dashboard ready ({path.name})")
    return path


RUNNERS: dict[str, Callable] = {
    "keys": step_keys,
    "probe": step_probe,
    "run": step_run,
    "score": step_score,
    "causes": step_causes,
    "counterfactual": step_counterfactual,
    "judge_check": step_judge_check,
    "report": step_report,
}


def run_steps(cfg: Config, steps: list[str], progress: Progress) -> None:
    """Run ``steps`` in workflow order. Raises ``Cancelled`` or the failing step's exception."""
    for sid in STEP_IDS:
        if sid in steps:
            progress.check()
            RUNNERS[sid](cfg, progress)
