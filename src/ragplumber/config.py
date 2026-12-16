"""Validated YAML configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STAGES = ("missing_from_corpus", "not_retrieved", "dropped_at_consolidation", "retrieved_not_used")
# Stages the counterfactual test can check. The reader isn't one: its input already held the evidence, so no change to
# that input can stand in for a better reader.
CF_STAGES = STAGES[:3]
DEFAULT_REFUSAL = "I don't know based on the available documents."


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ChunkingCfg(_Model):
    size: int = 1000
    overlap: int = 150
    splitter: Literal["builtin", "langchain"] = "builtin"


class CorpusCfg(_Model):
    loader: str = "folder"  # folder | jsonl | qasper | genai_rag
    path: str | None = None
    chunking: ChunkingCfg = ChunkingCfg()
    options: dict = Field(default_factory=dict)


class SelectorCfg(_Model):
    type: Literal["similarity", "mmr"] = "similarity"
    k: int = 5
    lambda_: float = Field(0.5, alias="lambda")

    @classmethod
    def parse(cls, spec: str) -> SelectorCfg:
        """Parse a CLI spec such as ``similarity:k=5`` or ``mmr:k=5,lambda=0.3``."""
        kind, _, rest = spec.partition(":")
        values: dict = {"type": kind}
        for part in filter(None, rest.split(",")):
            key, _, val = part.partition("=")
            values[key.strip()] = float(val) if key.strip() == "lambda" else int(val)
        return cls.model_validate(values)

    def label(self) -> str:
        return f"{self.type}_k{self.k}" + (f"_l{self.lambda_:g}" if self.type == "mmr" else "")


class LLMCfg(_Model):
    provider: str = "openai_compatible"  # openai_compatible | fake
    model: str = ""
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 512
    pause: float = 0.0  # seconds between calls, for rate-limited trial keys


class PipelineCfg(_Model):
    adapter: str = "simple"  # simple | langchain | fake
    embedding: str = "bow"  # bow | a sentence-transformers model name
    candidates_k: int = 20
    selector: SelectorCfg = SelectorCfg()
    personas: dict[str, str] = Field(default_factory=dict)  # persona -> prompt file or inline text
    sentence_range: dict[str, tuple[int, int]] = Field(default_factory=dict)
    llm: LLMCfg = LLMCfg()
    refusal: str = DEFAULT_REFUSAL


class JudgeCfg(_Model):
    provider: str = "hf_local"  # hf_local | openai_compatible | fake
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    quantize: str | None = "4bit"
    base_url: str | None = None
    api_key_env: str | None = None
    prompt_version: str = "v1"


class ProbeCfg(_Model):
    k: int = 20


class CounterfactualCfg(_Model):
    sample: int = 30
    stages: list[str] = Field(default_factory=lambda: list(CF_STAGES))
    # At the vector store, also test facts no chunk contains by adding the claim's own text as a chunk (a best case).
    # Without it, only facts split across two neighbouring chunks are tested there, using the two joined.
    synthetic_chunks: bool = False
    controls: list[Literal["rerun", "placebo"]] = Field(default_factory=lambda: ["rerun", "placebo"])
    personas: list[str] | None = None  # None = each question's reference persona
    seed: int = 7

    @field_validator("stages")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        v = [
            s for s in v if s != "retrieved_not_used"
        ]  # older configs listed the reader; it is no longer tested
        bad = [s for s in v if s not in CF_STAGES]
        if bad:
            raise ValueError(f"unknown counterfactual test stages {bad}; choose from {CF_STAGES}")
        return v


class CausesCfg(_Model):
    near_miss_depth: int = 3  # search to depth x candidates_k for near misses
    rank_cutoff_window: int = 3  # dropped candidates ranked <= final k + window are rank cutoffs
    mid_context: tuple[int, int] = (2, 4)  # 1-based positions counted as mid-context
    vocab_gap: float = 0.1  # content-word overlap below this is a vocabulary gap
    distractor_precision: float = 0.4  # chunk precision at or below this means distractors


class Config(_Model):
    name: str
    dataset: str
    corpus: CorpusCfg = CorpusCfg()
    pipeline: PipelineCfg = PipelineCfg()
    judge: JudgeCfg = JudgeCfg()
    probe: ProbeCfg = ProbeCfg()
    counterfactual: CounterfactualCfg = CounterfactualCfg()
    causes: CausesCfg = CausesCfg()
    output_dir: str = "runs"
    cache_path: str = "cache/verdicts.sqlite"
    keys_dir: str = "keys"
    base_dir: str = "."  # directory of the config file; relative paths resolve against it

    @model_validator(mode="before")
    @classmethod
    def _old_names(cls, data):
        """Configs written before the repair test became the counterfactual test still load."""
        if isinstance(data, dict) and "repair" in data:
            data = dict(data)
            old = data.pop("repair")
            data.setdefault("counterfactual", old)
        return data

    def path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else Path(self.base_dir) / q

    @property
    def run_dir(self) -> Path:
        return self.path(self.output_dir) / self.name

    @property
    def key_path(self) -> Path:
        return self.path(self.keys_dir) / f"{Path(self.dataset).stem}.json"

    def persona_prompt(self, persona: str) -> str:
        spec = self.pipeline.personas.get(persona)
        if spec is None:
            raise KeyError(f"no prompt configured for persona {persona!r}")
        p = self.path(spec)
        return p.read_text(encoding="utf-8") if p.suffix in {".txt", ".md"} and p.exists() else spec

    def config_hash(self) -> str:
        """Hash of the settings that change generated answers or verdicts (not the counterfactual test, causes or paths)."""
        payload = self.model_dump(mode="json", include={"dataset", "corpus", "pipeline", "judge"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw.setdefault("base_dir", str(path.parent))
    return Config.model_validate(raw)
