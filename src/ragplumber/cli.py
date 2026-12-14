"""Command line: ``ragplumber <step> --config configs/x.yaml``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .config import Config, load_config

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Find where facts leak out of a RAG pipeline."
)
keys_app = typer.Typer(no_args_is_help=True, help="Build and inspect the frozen answer key.")
prepare_app = typer.Typer(no_args_is_help=True, help="Download and prepare datasets.")
app.add_typer(keys_app, name="keys")
app.add_typer(prepare_app, name="prepare")

ConfigOpt = typer.Option(..., "--config", "-c", exists=True, dir_okay=False, help="YAML config")
DryRun = typer.Option(False, "--dry-run", help="Print upper bounds on model calls and stop")


def _cfg(path: Path) -> Config:
    return load_config(path)


def _print_json(obj) -> None:
    typer.echo(json.dumps(obj, indent=1))


def _personas(cfg: Config, dataset) -> list[str]:
    return list(cfg.pipeline.personas) or sorted({p for q in dataset.values() for p in q.personas})


def _progress():
    """Progress that prints library log lines and step summaries, as the CLI always has."""
    from .workflow import Progress

    def show(e: dict) -> None:
        if e["type"] in ("log", "finish") and e.get("message"):
            typer.echo(e["message"])

    return Progress(on_event=show)


def _dry(cfg: Config) -> None:
    from .budget import estimate
    from .data import load_dataset
    from .io import read_json, read_jsonl
    from .runs import RunFiles

    ds = load_dataset(cfg.path(cfg.dataset))
    done = {r["qid"] for r in read_jsonl(RunFiles(cfg.run_dir).run)}
    _print_json(estimate(cfg, ds, read_json(cfg.key_path), done))


@keys_app.command("build")
def keys_build(config: Path = ConfigOpt, dry_run: bool = DryRun):
    """Extract gold claims from every gold answer once and freeze them."""
    from .workflow import step_keys

    cfg = _cfg(config)
    if dry_run:
        return _dry(cfg)
    step_keys(cfg, _progress())
    typer.echo(f"answer key -> {cfg.key_path}")


@app.command()
def probe(config: Path = ConfigOpt):
    """Search the whole corpus for every gold claim (upper bound on missing content)."""
    from .workflow import step_probe

    step_probe(_cfg(config), _progress())


@app.command()
def run(
    config: Path = ConfigOpt,
    dry_run: bool = DryRun,
    limit: int = typer.Option(0, help="Only the first N questions"),
):
    """Generate: retrieve once per question and answer once per persona (RAG LLM calls)."""
    from .runs import RunFiles
    from .workflow import step_run

    cfg = _cfg(config)
    if dry_run:
        return _dry(cfg)
    rows = step_run(cfg, _progress(), limit)
    typer.echo(f"{len(rows)} questions in {RunFiles(cfg.run_dir).run}")


@app.command()
def score(config: Path = ConfigOpt, dry_run: bool = DryRun):
    """Score saved answers with the judge (cached, resumable), then write ledgers and the summary."""
    from .workflow import step_score

    cfg = _cfg(config)
    if dry_run:
        return _dry(cfg)
    out = step_score(cfg, _progress())
    _print_json(out["summary"])


@app.command()
def summarize(config: Path = ConfigOpt):
    """Rebuild ledgers and the summary from saved verdicts (no model calls)."""
    from .runs import build_ledgers

    _print_json(build_ledgers(_cfg(config), log=typer.echo)["summary"])


@app.command()
def replay(
    config: Path = ConfigOpt,
    selector: str = typer.Option(..., help="e.g. similarity:k=5 or mmr:k=8,lambda=0.3"),
    n_boot: int = typer.Option(2000, help="Bootstrap resamples"),
):
    """Re-pick final chunks from the saved candidates (no RAG LLM calls) and compare retrieval with the base run."""
    from .compare import compare as compare_frames
    from .compare import format_table
    from .config import SelectorCfg
    from .embeddings import build_embedder
    from .factory import build_verdicts
    from .replay import replay_frames, replay_run
    from .runs import load_artifacts, load_ledgers

    cfg = _cfg(config)
    sel = SelectorCfg.parse(selector)
    a = load_artifacts(cfg)
    out_dir = cfg.run_dir.parent / f"{cfg.name}__replay_{sel.label()}"
    rows = replay_run(
        a["run"],
        a["dataset"],
        a["key"],
        build_verdicts(cfg),
        sel,
        build_embedder(cfg.pipeline.embedding),
        out_dir / "replay.jsonl",
        log=typer.echo,
    )
    base = load_ledgers(cfg.run_dir)
    table = compare_frames(base, replay_frames(rows, a["dataset"], a["key"]), n_boot=n_boot)
    table.to_csv(out_dir / "comparison.csv", index=False)
    typer.echo(format_table(table, cfg.pipeline.selector.label(), sel.label()))


@app.command()
def compare(
    run_a: Path = typer.Argument(..., exists=True, file_okay=False, help="Baseline run directory"),
    run_b: Path = typer.Argument(..., exists=True, file_okay=False, help="Candidate run directory"),
    n_boot: int = typer.Option(2000, help="Bootstrap resamples"),
    seed: int = typer.Option(0),
):
    """Paired comparison of two runs on the same questions, with 95% intervals on every difference."""
    from .compare import compare as compare_frames
    from .compare import format_table
    from .runs import load_ledgers

    table = compare_frames(load_ledgers(run_a), load_ledgers(run_b), n_boot=n_boot, seed=seed)
    table.to_csv(run_b / f"comparison_vs_{run_a.name}.csv", index=False)
    typer.echo(format_table(table, run_a.name, run_b.name))


@app.command()
def causes(config: Path = ConfigOpt):
    """Give every lost claim one or more rule-based causes (near miss, redundancy penalty, mid-context, ...)."""
    from .workflow import Progress, step_causes

    table = step_causes(_cfg(config), Progress())
    typer.echo(table.to_string(index=False))


@app.command()
def counterfactual(
    config: Path = ConfigOpt,
    sample: int = typer.Option(0, help="Questions per stage (default: counterfactual.sample in the config)"),
    dry_run: bool = DryRun,
    n_boot: int = typer.Option(2000, help="Bootstrap resamples"),
):
    """The counterfactual test: check each diagnosis by putting the missing evidence back and asking again, net of
    control and placebo runs. Changes nothing in your pipeline."""
    from .counterfactual import format_summary
    from .workflow import counterfactual_plan, step_counterfactual

    cfg = _cfg(config)
    if dry_run:
        _print_json(counterfactual_plan(cfg, sample))
        return
    summary = step_counterfactual(cfg, _progress(), sample, n_boot)
    typer.echo(format_summary(summary))


app.command("repair", hidden=True, help="Old name for `counterfactual`.")(counterfactual)


@app.command("judge-check")
def judge_check_cmd(
    config: Path = ConfigOpt,
    n: int = typer.Option(25, help="Gold claims to sample"),
    seed: int = typer.Option(0),
    threshold: float = typer.Option(0.9, help="Warn when a test's accuracy falls below this"),
    flag: bool = typer.Option(True, help="Flag gold claims with specificity 1-2 as vague in the answer key"),
    export: int = typer.Option(0, help="Write this many random real verdicts to CSV for a human spot check"),
    import_: Path = typer.Option(
        None, "--import", exists=True, dir_okay=False, help="A labelled spot-check CSV"
    ),
    dry_run: bool = DryRun,
):
    """Judge report card: six perturbation tests per sampled gold claim, accuracy by claim specificity."""
    from .data import load_answer_key, load_dataset
    from .factory import build_verdicts
    from .io import by_qid, read_jsonl, write_json
    from .validate_judge import (
        TESTS,
        export_spot_check,
        flag_vague,
        format_card,
        import_spot_check,
        judge_check,
        spot_check_items,
    )

    cfg = _cfg(config)
    out = cfg.run_dir
    if import_ is not None:
        res = import_spot_check(import_)
        write_json(out / "judge_spot_check.json", res)
        _print_json(res)
        return
    dataset, key = load_dataset(cfg.path(cfg.dataset)), load_answer_key(cfg.key_path)
    if dry_run:
        n_claims = sum(len(c) for e in key.values() for c in e["claims"].values())
        _print_json(
            {
                "judge_calls_max": min(n, n_claims) * (len(TESTS) - 1 + len(TESTS) + 1)
                + (n_claims if flag else 0)
            }
        )
        return
    verdicts = build_verdicts(cfg)
    if export:
        run = by_qid(read_jsonl(out / "run.jsonl"))
        path = export_spot_check(
            spot_check_items(run, key, verdicts, export, seed), out / "judge_spot_check.csv"
        )
        typer.echo(f"wrote {path}; fill in human_label (yes/no) and run judge-check --import {path}")
        return
    card = judge_check(dataset, key, verdicts, out, n=n, seed=seed, threshold=threshold)
    if flag:
        key, n_vague = flag_vague(key, verdicts)
        write_json(cfg.key_path, key)
        typer.echo(f"flagged {n_vague} vague gold claims in {cfg.key_path}")
    typer.echo(format_card(card))
    typer.echo(f"judge: {verdicts.stats()}")


@app.command()
def report(
    runs: list[Path] = typer.Argument(
        ..., exists=True, file_okay=False, help="Run directories; the first is the baseline"
    ),
    out: Path = typer.Option(None, "--out", "-o", help="HTML path (default: <first run>/report.html)"),
    n_boot: int = typer.Option(2000, help="Bootstrap resamples"),
    seed: int = typer.Option(0),
):
    """Where claims are lost, counterfactual test, failure table, answer-claim 2x2, comparison and per-question view as one
    HTML file."""
    from .io import read_json
    from .report import build_report, failure_table, funnel_table
    from .runs import RunFiles, load_ledgers

    path = build_report(list(runs), out or runs[0] / "report.html", n_boot=n_boot, seed=seed)
    for r in runs:
        gold = load_ledgers(r)["gold"]
        failure_table(gold).to_csv(r / "failure_table.csv", index=False)
        funnel_table(gold, read_json(RunFiles(r).counterfactual_summary, default=None)).to_csv(
            r / "funnel.csv", index=False
        )
    typer.echo(f"wrote {path}")


@app.command()
def ui(
    configs: list[Path] = typer.Option(
        [Path("configs")], "--configs", "-c", help="Config files or folders to offer (default: ./configs)"
    ),
    port: int = typer.Option(8765, help="Port on localhost"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't open a browser tab"),
):
    """Open the local web app: choose questions with gold answers, follow each step, then view the dashboard."""
    from .ui import serve

    serve(configs, port=port, open_browser=not no_browser, echo=typer.echo)


@app.command("init-toy")
def init_toy(directory: Path = typer.Argument(Path("toy"), help="Where to write the toy example")):
    """Write the three-question toy example (no models or network needed)."""
    from . import toy
    from .io import write_jsonl

    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "toy.jsonl", toy.dataset_rows())
    (directory / "toy.yaml").write_text(
        "name: toy\n"
        "dataset: toy.jsonl\n"
        "corpus: {loader: toy}\n"
        "pipeline:\n"
        "  adapter: toy\n"
        "  candidates_k: 20\n"
        "  selector: {type: similarity, k: 3}\n"
        "  personas: {engineering: unused, marketing: unused}\n"
        "  sentence_range: {engineering: [1, 5], marketing: [1, 1]}\n"
        "judge: {provider: fake}\n"
        "probe: {k: 20}\n"
        "counterfactual: {sample: 3}\n"
    )
    typer.echo(f"toy example written to {directory}/ ; try: ragplumber keys build -c {directory}/toy.yaml")


@prepare_app.command("qasper")
def prepare_qasper_cmd(
    source: Path = typer.Option(..., exists=True, help="Qasper release JSON, e.g. qasper-dev-v0.3.json"),
    out: Path = typer.Option(Path("data/qasper"), help="Output directory"),
    n: int = typer.Option(100, help="Questions to sample"),
    seed: int = typer.Option(42),
    distractors: int = typer.Option(50, help="Extra papers with no sampled question"),
):
    """Sample free-form Qasper questions and write docs.jsonl plus a dataset file."""
    from .corpus.qasper import prepare_qasper

    docs, ds = prepare_qasper(source, out, n=n, seed=seed, distractors=distractors)
    typer.echo(f"wrote {docs} and {ds}")


@prepare_app.command("genai-rag")
def prepare_genai_rag_cmd(
    out: Path = typer.Option(Path("data/genai_rag"), help="Output directory"),
    pause: float = typer.Option(0.5, help="Seconds between downloads"),
):
    """Download the GenAI RAG corpus (36 arXiv papers, Wikipedia, blogs, enterprise pages) and its question sets."""
    from .corpus.genai_rag import prepare_genai_rag

    report = prepare_genai_rag(out, pause=pause, log=typer.echo)
    ref = report["reference_chunks"]
    typer.echo("")
    typer.echo("| source | chunks | original build |")
    typer.echo("| --- | --- | --- |")
    for k in ("agent_post", "arxiv", "wikipedia", "blogs", "enterprise", "total"):
        typer.echo(f"| {k} | {report['chunks'].get(k, 0)} | {ref[k]} |")
    if report["failed"]:
        typer.echo(f"\n{len(report['failed'])} sources failed; rerun to retry (finished downloads are kept):")
        for f in report["failed"]:
            typer.echo(f"  {f}")
    typer.echo(
        f"\nwrote {out}/docs.jsonl, genai_rag_validation.jsonl (75 questions) and genai_rag_test.jsonl (30 questions)"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
