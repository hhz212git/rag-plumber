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
prepare_app = typer.Typer(no_args_is_help=True, help="Prepare public datasets.")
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
    from .data import build_answer_key, load_dataset
    from .factory import build_verdicts

    cfg = _cfg(config)
    if dry_run:
        return _dry(cfg)
    v = build_verdicts(cfg)
    key = build_answer_key(load_dataset(cfg.path(cfg.dataset)), v, cfg.key_path, log=typer.echo)
    typer.echo(f"answer key: {len(key)} questions -> {cfg.key_path} ({v.stats()})")


@app.command()
def probe(config: Path = ConfigOpt):
    """Search the whole corpus for every gold claim (upper bound on missing content)."""
    from .data import load_answer_key
    from .factory import build_store, build_verdicts
    from .probe import probe_key
    from .runs import RunFiles

    cfg = _cfg(config)
    v = build_verdicts(cfg)
    probe_key(
        load_answer_key(cfg.key_path),
        build_store(cfg),
        v,
        cfg.probe.k,
        RunFiles(cfg.run_dir).coverage,
        log=typer.echo,
    )
    typer.echo(f"probe done ({v.stats()})")


@app.command()
def run(
    config: Path = ConfigOpt,
    dry_run: bool = DryRun,
    limit: int = typer.Option(0, help="Only the first N questions"),
):
    """Generate: retrieve once per question and answer once per persona (RAG LLM calls)."""
    from .data import load_dataset
    from .factory import build_pipeline
    from .generate import generate_run
    from .runs import RunFiles, write_manifest

    cfg = _cfg(config)
    if dry_run:
        return _dry(cfg)
    ds = load_dataset(cfg.path(cfg.dataset))
    write_manifest(cfg)
    qids = list(ds)[:limit] if limit else None
    rows = generate_run(
        build_pipeline(cfg),
        ds,
        RunFiles(cfg.run_dir).run,
        _personas(cfg, ds),
        cfg.pipeline.candidates_k,
        qids,
        log=typer.echo,
    )
    typer.echo(f"{len(rows)} questions in {RunFiles(cfg.run_dir).run}")


@app.command()
def score(config: Path = ConfigOpt, dry_run: bool = DryRun):
    """Score saved answers with the judge (cached, resumable), then write ledgers and the summary."""
    from .data import load_answer_key, load_dataset
    from .factory import build_verdicts
    from .runs import RunFiles, build_ledgers
    from .score import score_run

    cfg = _cfg(config)
    if dry_run:
        return _dry(cfg)
    v = build_verdicts(cfg)
    files = RunFiles(cfg.run_dir)
    score_run(
        files.run,
        load_dataset(cfg.path(cfg.dataset)),
        load_answer_key(cfg.key_path),
        v,
        files.scores,
        cfg.pipeline.refusal,
        log=typer.echo,
    )
    typer.echo(f"scoring done ({v.stats()})")
    out = build_ledgers(cfg, log=typer.echo)
    _print_json(out["summary"])


@app.command()
def summarize(config: Path = ConfigOpt):
    """Rebuild ledgers and the summary from saved verdicts (no model calls)."""
    from .runs import build_ledgers

    _print_json(build_ledgers(_cfg(config), log=typer.echo)["summary"])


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
        "repair: {sample: 3}\n"
    )
    typer.echo(f"toy example written to {directory}/ ; try: ragplumber keys build -c {directory}/toy.yaml")


@prepare_app.command("qasper")
def prepare_qasper_cmd(
    source: Path = typer.Option(..., exists=True, help="Qasper release JSON, e.g. qasper-dev-v0.3.json"),
    out: Path = typer.Option(Path("data/qasper"), help="Output directory"),
    n: int = typer.Option(100, help="Questions to sample"),
    seed: int = typer.Option(267),
    distractors: int = typer.Option(50, help="Extra papers with no sampled question"),
):
    """Sample free-form Qasper questions and write docs.jsonl plus a dataset file."""
    from .corpus.qasper import prepare_qasper

    docs, ds = prepare_qasper(source, out, n=n, seed=seed, distractors=distractors)
    typer.echo(f"wrote {docs} and {ds}")


if __name__ == "__main__":  # pragma: no cover
    app()
