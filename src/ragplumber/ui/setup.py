"""What the UI needs before a run: the configs it can use, their questions, readiness checks and call estimates,
and creating a run directory with its own question subset and config."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import yaml

from ..config import Config, load_config
from ..data import load_dataset
from ..io import read_json, read_jsonl, write_json
from ..types import Question

PATH_FIELDS = ("dataset", "output_dir", "cache_path", "keys_dir")


def discover_configs(roots: list[Path]) -> list[dict]:
    """Every YAML config under ``roots`` that loads, with its dataset size."""
    found, seen = [], set()
    for root in roots:
        paths = sorted(root.glob("*.yaml")) if root.is_dir() else [root]
        for p in paths:
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                cfg = load_config(rp)
            except Exception:  # not a ragplumber config
                continue
            ds_path = cfg.path(cfg.dataset)
            n = sum(1 for _ in ds_path.open()) if ds_path.exists() else 0
            try:
                ready = all(c["ok"] for c in readiness(cfg))
            except Exception:
                ready = False
            found.append(
                {
                    "path": str(rp),
                    "file": p.name,
                    "name": cfg.name,
                    "dataset": str(ds_path.resolve()),
                    "n_questions": n,
                    "dataset_exists": ds_path.exists(),
                    "ready": ready,
                }
            )
    # prepared datasets first, then the most questions: usually the full benchmark
    return sorted(found, key=lambda c: (not c["dataset_exists"], -c["n_questions"], c["file"]))


def _short(p: Path) -> str:
    """A path relative to the working folder when it is inside it."""
    p = p.resolve()
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def _scorable(q: Question) -> bool:
    return any(g and g.strip() for g in q.gold.values())


def question_list(cfg: Config) -> list[dict]:
    """The config's questions, plus questions without gold answers from a sibling test file, marked unscorable."""
    ds_path = cfg.path(cfg.dataset)
    out = []
    for q in load_dataset(ds_path).values():
        ref = q.gold.get(q.reference) or next(iter(q.gold.values()), "")
        out.append(
            {
                "qid": q.qid,
                "question": q.question,
                "personas": sorted(q.gold),
                "gold": ref,
                "scorable": _scorable(q),
                "set": "validation",
            }
        )
    sibling = ds_path.with_name(ds_path.name.replace("validation", "test"))
    if "validation" in ds_path.name and sibling.exists():
        for r in read_jsonl(sibling):
            out.append(
                {
                    "qid": str(r["qid"]),
                    "question": r["question"],
                    "personas": [],
                    "gold": "",
                    "scorable": False,
                    "set": "test",
                }
            )
    return out


# --- readiness ----------------------------------------------------------------------------------------------------


def _local(url: str | None) -> bool:
    return bool(url) and urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}


def _endpoint_check(label: str, provider: str, base_url: str | None, model: str, key_env: str | None) -> dict:
    if provider == "fake":
        return {"label": label, "ok": True, "detail": "rule-based stand-in (no model)"}
    if key_env and not os.environ.get(key_env):
        return {
            "label": label,
            "ok": False,
            "detail": f"{key_env} is not set in the terminal that started the UI",
            "fix": f"Stop the UI, run `export {key_env}=...`, then start `ragplumber ui` again.",
        }
    if _local(base_url):
        import httpx

        try:
            r = httpx.get(base_url.rstrip("/") + "/models", timeout=2)
            r.raise_for_status()
            ids = {m.get("id") for m in r.json().get("data", [])}
        except Exception:
            return {
                "label": label,
                "ok": False,
                "detail": f"nothing is answering at {base_url}",
                "fix": "Start your local model server, e.g. `brew services start ollama`.",
            }
        if model not in ids and f"{model}:latest" not in ids:
            return {
                "label": label,
                "ok": False,
                "detail": f"{model} is not available at {base_url}",
                "fix": f"Download it, e.g. `ollama pull {model}`.",
            }
        return {"label": label, "ok": True, "detail": f"{model} at {base_url}"}
    return {"label": label, "ok": True, "detail": f"{model} at {base_url or 'the default endpoint'}"}


def readiness(cfg: Config) -> list[dict]:
    checks = []
    ds_path = cfg.path(cfg.dataset)
    if ds_path.exists():
        n = sum(_scorable(q) for q in load_dataset(ds_path).values())
        checks.append({"label": "Questions", "ok": n > 0, "detail": f"{n} questions with gold answers"})
    else:
        checks.append(
            {
                "label": "Questions",
                "ok": False,
                "detail": f"{_short(ds_path)} does not exist",
                "fix": "Run `ragplumber prepare genai-rag --out data/genai_rag`.",
            }
        )
    if cfg.corpus.loader == "toy":
        checks.append({"label": "Corpus", "ok": True, "detail": "built-in toy corpus"})
    elif cfg.corpus.path and cfg.path(cfg.corpus.path).exists():
        checks.append({"label": "Corpus", "ok": True, "detail": _short(cfg.path(cfg.corpus.path))})
    else:
        checks.append(
            {
                "label": "Corpus",
                "ok": False,
                "detail": "the corpus has not been downloaded",
                "fix": "Run `ragplumber prepare genai-rag --out data/genai_rag`.",
            }
        )
    emb = cfg.pipeline.embedding
    if (
        cfg.pipeline.adapter not in ("toy", "fake")
        and emb != "bow"
        and not importlib.util.find_spec("sentence_transformers")
    ):
        checks.append(
            {
                "label": "Embeddings",
                "ok": False,
                "detail": f"{emb} needs sentence-transformers",
                "fix": 'Run `pip install -e ".[embeddings]"`.',
            }
        )
    if cfg.pipeline.adapter in ("toy", "fake"):
        checks.append({"label": "Reader", "ok": True, "detail": "scripted pipeline (no model)"})
    else:
        llm = cfg.pipeline.llm
        checks.append(_endpoint_check("Reader", llm.provider, llm.base_url, llm.model, llm.api_key_env))
    j = cfg.judge
    if j.provider == "hf_local":
        ok = False
        if importlib.util.find_spec("torch"):
            try:
                import torch

                ok = bool(torch.cuda.is_available())
            except Exception:
                ok = False
        checks.append(
            {
                "label": "Judge",
                "ok": ok,
                "detail": f"{j.model} in {j.quantize or 'full'} precision"
                + ("" if ok else " needs an NVIDIA GPU"),
                **(
                    {}
                    if ok
                    else {
                        "fix": "Pick a config whose judge runs through Ollama, e.g. genai_rag_ollama_judge.yaml."
                    }
                ),
            }
        )
    else:
        checks.append(_endpoint_check("Judge", j.provider, j.base_url, j.model, j.api_key_env))
    return checks


# --- estimates and run creation --------------------------------------------------------------------------------------


def estimate_calls(cfg: Config, qids: list[str], steps: list[str]) -> dict:
    from ..budget import _claims, estimate

    ds = load_dataset(cfg.path(cfg.dataset))
    sub = {q: ds[q] for q in qids if q in ds}
    e = estimate(cfg, sub, None)
    judge = e["judge_calls_keys"] + e["judge_calls_probe_max"] + e["judge_calls_score_max"]
    reader = e["rag_llm_calls_run"] + (
        e["rag_llm_calls_counterfactual_max"] if "counterfactual" in steps else 0
    )
    if "judge_check" in steps:
        n_claims = sum(sum(_claims(q, None).values()) for q in sub.values())
        judge += min(25, n_claims) * 12  # specificity, five rewrites and six support checks per claim
    return {"questions": len(sub), "reader_calls_max": reader, "judge_calls_max": judge}


def safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name.strip()).strip("-.")
    return name[:60] or time.strftime("run-%Y%m%d-%H%M%S")


def _absolute(raw: dict, base: Path) -> dict:
    def fix(v):
        return v if v is None or Path(v).is_absolute() else str((base / v).resolve())

    for f in PATH_FIELDS:
        if f in raw:
            raw[f] = fix(raw[f])
    for f in ("output_dir", "cache_path", "keys_dir"):  # defaults are relative to the config's folder
        raw.setdefault(
            f, fix({"output_dir": "runs", "cache_path": "cache/verdicts.sqlite", "keys_dir": "keys"}[f])
        )
    corpus = raw.get("corpus") or {}
    if corpus.get("path"):
        corpus["path"] = fix(corpus["path"])
    personas = (raw.get("pipeline") or {}).get("personas") or {}
    for p, spec in personas.items():
        cand = base / str(spec)
        if cand.suffix in {".txt", ".md"} and cand.exists():
            personas[p] = str(cand.resolve())
    return raw


def create_run(config_path: str | Path, qids: list[str], name: str, steps: list[str]) -> tuple[Config, Path]:
    """Write ``<output_dir>/<name>/`` with the chosen questions, a self-contained config and run metadata."""
    config_path = Path(config_path)
    base = load_config(config_path)
    rows = [r for r in read_jsonl(base.path(base.dataset)) if str(r["qid"]) in set(qids)]
    if not rows:
        raise ValueError("none of the chosen questions are in this config's dataset")
    out_root = base.path(base.output_dir).resolve()
    stem = name = safe_name(name)
    n = 1
    while (out_root / name).exists():
        n += 1
        name = f"{stem}_{n}"
    run_dir = out_root / name
    run_dir.mkdir(parents=True)
    subset = run_dir / f"{name}.jsonl"  # its stem names the answer key, so every run gets its own
    subset.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    raw = _absolute(raw, config_path.parent.resolve())
    raw["name"], raw["dataset"] = name, str(subset)
    raw["output_dir"] = str(out_root)
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    write_json(
        run_dir / "ui_run.json",
        {
            "name": name,
            "base_config": str(config_path.resolve()),
            "qids": [str(r["qid"]) for r in rows],
            "steps": steps,
            "created": time.time(),
        },
    )
    return load_config(cfg_path), cfg_path


def list_runs(output_dirs: list[Path]) -> list[dict]:
    runs = []
    for root in {p.resolve() for p in output_dirs if p.exists()}:
        for d in root.iterdir():
            meta = read_json(d / "ui_run.json") if d.is_dir() else None
            if not meta:
                continue
            status = read_json(d / "status.json") or {}
            runs.append(
                {
                    "id": d.name,
                    "dir": str(d),
                    "created": meta.get("created", 0),
                    "n_questions": len(meta.get("qids", [])),
                    "status": status.get("status", "unknown"),
                    "has_report": (d / "report.html").exists(),
                }
            )
    return sorted(runs, key=lambda r: -r["created"])
