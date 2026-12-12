"""Build the store, pipeline and verdicts from a config."""

from __future__ import annotations

from .cache import VerdictCache, Verdicts
from .config import Config
from .corpus.loaders import load_corpus
from .embeddings import build_embedder
from .judges import build_checks
from .store import InMemoryStore


def build_store(cfg: Config) -> InMemoryStore:
    chunks = load_corpus(cfg.corpus, cfg.path("."))
    return InMemoryStore(chunks, build_embedder(cfg.pipeline.embedding))


def build_pipeline(cfg: Config, store: InMemoryStore | None = None):
    p = cfg.pipeline
    if p.adapter == "toy":
        from .toy import toy_pipeline

        return toy_pipeline()
    store = store or build_store(cfg)
    from .pipelines.simple import LLMReader, RuleReader, SimplePipeline

    if p.adapter == "fake":
        reader = RuleReader({k: v[1] for k, v in p.sentence_range.items()}, refusal=p.refusal)
    elif p.adapter == "simple":
        from .llm import OpenAICompatibleLLM

        llm = OpenAICompatibleLLM(
            p.llm.model, p.llm.base_url, p.llm.api_key_env, p.llm.temperature, p.llm.max_tokens, p.llm.pause
        )
        reader = LLMReader(llm, {persona: cfg.persona_prompt(persona) for persona in p.personas})
    elif p.adapter == "langchain":
        raise ValueError(
            "the LangChain adapter wraps your own vector store and chat model; build it in Python with "
            "ragplumber.pipelines.langchain.LangChainPipeline and call the step functions directly"
        )
    else:
        raise ValueError(f"unknown pipeline adapter {p.adapter!r}")
    return SimplePipeline(store, p.selector, reader, store.embedder)


def build_verdicts(cfg: Config) -> Verdicts:
    return Verdicts(build_checks(cfg.judge), VerdictCache(cfg.path(cfg.cache_path)))
