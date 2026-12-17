"""Single-file HTML report: questions, a pipeline diagram of where gold claims are lost, counterfactual test, failure
table, answer 2x2, judge report card and comparison. Opens offline; nothing is loaded from the network."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from .. import __version__
from ..compare import compare
from ..config import CF_STAGES
from ..io import read_json, read_jsonl
from ..runs import RunFiles, load_ledgers
from .metrics_view import metrics_view
from .pipeline import pipeline_view
from .tables import ANSWER_CELL_LABELS, answer_2x2, failure_table


def _fmt(x, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.1%}" if pct else f"{x:.3f}"
    return str(x)


def _table(df: pd.DataFrame, pct_cols: tuple[str, ...] = ()) -> list[list[str]]:
    return [
        [_fmt(v, c in pct_cols) for c, v in zip(df.columns, row, strict=True)]
        for row in df.itertuples(index=False)
    ]


def _questions(led: dict) -> list[dict]:
    gold, run = led["gold"], led["run"]
    out = []
    for qid, row in run.items():
        g = gold[gold["qid"] == qid]
        personas = []
        for p, ans in row["answers"].items():
            claims = g[g["persona"] == p]
            personas.append(
                {
                    "persona": p,
                    "answer": ans,
                    "claims": [
                        {
                            "claim": r.claim,
                            "label": r.label,
                            "cause": (getattr(r, "causes", "") or "").replace(",", ", "),
                        }
                        for r in claims.itertuples()
                    ],
                }
            )
        lost = int(
            g["label"]
            .isin(["missing_from_corpus", "not_retrieved", "dropped_at_consolidation", "retrieved_not_used"])
            .sum()
        )
        out.append(
            {
                "qid": qid,
                "question": row["question"],
                "lost": lost,
                "candidates": [c["chunk_id"] for c in row["candidates"]],
                "final": [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in row["final"]],
                "personas": personas,
            }
        )
    return out


def _metrics_rows(summary: dict) -> list[tuple[str, str, str]]:
    rows = [("retrieval", k, _fmt(v)) for k, v in summary["retrieval"].items()]
    for p, m in summary["personas"].items():
        rows += [(p, k, _fmt(v)) for k, v in m.items()]
    return rows


def run_section(run_dir: Path, n_boot: int = 2000, seed: int = 0) -> dict:
    files = RunFiles(run_dir)
    led = load_ledgers(run_dir)
    counterfactual = read_json(files.counterfactual_summary, default=None)
    pipeline = pipeline_view(
        led["gold"],
        {qid: row["question"] for qid, row in led["run"].items()},
        (led.get("manifest") or {}).get("config"),
        read_jsonl(files.counterfactual),
    )
    fail = failure_table(led["gold"])
    twobytwo = {
        p: {
            "rows": [
                [r, *[f"{int(t.loc[r, c])} {ANSWER_CELL_LABELS[(r, c)]}" for c in t.columns]] for r in t.index
            ],
            "columns": list(t.columns),
        }
        for p, t in answer_2x2(led["answer_claims"]).items()
    }
    counterfactual_rows = []
    for stage, s in (counterfactual or {}).items():
        if stage not in CF_STAGES:  # older runs also tested the reader
            continue
        net = s.get("net_recovery") or {}
        counterfactual_rows.append(
            [
                stage,
                str(s["n_questions"]),
                _fmt(s["recovery_rate"].get("value"), True),
                _fmt(s.get("rerun_recovery"), True),
                _fmt(s.get("placebo_recovery"), True),
                f"{_fmt(net.get('diff'), True)} ({_fmt(net.get('lo'), True)} to {_fmt(net.get('hi'), True)})"
                if net
                else "n/a",
                _fmt((s.get("collateral_loss") or {}).get("diff"), True),
                f"{_fmt(s.get('claim_recall_micro_now'), True)} to {_fmt((s.get('recoverable_claim_recall') or {}).get('value'), True)}",
            ]
        )
    judge = read_json(run_dir / "judge_card.json", default=None)
    return {
        "name": run_dir.name,
        "led": led,
        "summary": led["summary"],
        "metrics": _metrics_rows(led["summary"]),
        "pipeline": pipeline,
        "metrics_view": metrics_view(
            led, pipeline["views"], (led.get("manifest") or {}).get("config"), n_boot=n_boot, seed=seed
        ),
        "failure_cols": list(fail.columns),
        "failure": _table(fail, ("share_of_persona_claims",)),
        "twobytwo": twobytwo,
        "counterfactual": counterfactual_rows,
        "judge": judge,
        "questions": _questions(led),
        "manifest": led["manifest"],
    }


def build_report(run_dirs: list[Path], out: Path, n_boot: int = 2000, seed: int = 0) -> Path:
    out = Path(out)
    runs = [run_section(Path(d), n_boot=n_boot, seed=seed) for d in run_dirs]
    comparisons = []
    base = runs[0]
    for other in runs[1:]:
        df = compare(base["led"], other["led"], n_boot=n_boot, seed=seed)
        rows = [
            [
                r.scope,
                r.metric,
                _fmt(r.a),
                _fmt(r.b),
                f"{r.diff:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})"
                if r.diff is not None and r.lo is not None
                else "n/a",
                r.verdict,
                str(r.n_questions),
            ]
            for r in df.itertuples()
        ]
        comparisons.append({"a": base["name"], "b": other["name"], "rows": rows})
    env = Environment(
        loader=PackageLoader("ragplumber", "report"), autoescape=select_autoescape(["html", "j2"])
    )
    page = env.get_template("template.html.j2").render(
        runs=runs, comparisons=comparisons, version=__version__
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
