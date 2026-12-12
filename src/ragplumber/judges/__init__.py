"""Judges and the checks built on them."""

from __future__ import annotations

from ..config import JudgeCfg
from .checks import Checks, LLMChecks
from .fake import FakeChecks

__all__ = ["Checks", "LLMChecks", "FakeChecks", "build_checks"]


def build_checks(cfg: JudgeCfg) -> Checks:
    if cfg.provider == "fake":
        return FakeChecks()
    if cfg.provider == "hf_local":
        from .hf_local import HFLocalJudge

        return LLMChecks(HFLocalJudge(cfg.model, cfg.quantize), cfg.prompt_version)
    if cfg.provider == "openai_compatible":
        from ..llm import OpenAICompatibleLLM

        judge = OpenAICompatibleLLM(cfg.model, cfg.base_url, cfg.api_key_env, temperature=0.0, max_tokens=512)
        return LLMChecks(judge, cfg.prompt_version)
    raise ValueError(f"unknown judge provider {cfg.provider!r}")
