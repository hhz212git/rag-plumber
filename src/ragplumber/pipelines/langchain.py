"""Adapter for a LangChain vector store plus chat model. Needs the ``[langchain]`` extra.

Usage::

    from ragplumber.pipelines.langchain import LangChainPipeline
    pipe = LangChainPipeline(vectorstore, chat_model, prompts={"engineering": "..."}, selector=SelectorCfg(k=5))

``candidates`` runs a similarity search for the top K; ``select`` re-picks from those candidates with the
configured selector (similarity or MMR), so replay reproduces exactly what the live pipeline does.
"""

from __future__ import annotations

from ..config import SelectorCfg
from ..selectors import select as run_selector
from ..types import Chunk
from .base import format_context, user_message


def _to_chunk(doc, rank: int) -> Chunk:
    md = doc.metadata or {}
    doc_id = str(md.get("doc_id", md.get("doc_num", md.get("source", "doc"))))
    index = int(md.get("split_id", md.get("chunk_index", md.get("index", -1))))
    chunk_id = str(md.get("chunk_id", f"{doc_id}#{index if index >= 0 else rank}"))
    return Chunk(
        doc_id=doc_id,
        chunk_id=chunk_id,
        text=doc.page_content,
        source=str(md.get("doc_source", md.get("source", ""))),
        index=index,
    )


class _LCEmbedder:
    def __init__(self, embeddings):
        self.embeddings = embeddings

    def embed(self, texts):  # pragma: no cover - needs a real embedding model
        import numpy as np

        v = np.asarray(self.embeddings.embed_documents(texts), dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


class LangChainPipeline:  # pragma: no cover - exercised with real models only
    def __init__(self, vectorstore, chat_model, prompts: dict[str, str], selector: SelectorCfg | None = None):
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
        except ImportError as e:
            raise ImportError('install the langchain extra: pip install "rag-plumber[langchain]"') from e
        self.vectorstore = vectorstore
        self.selector = selector or SelectorCfg()
        self.embedder = _LCEmbedder(vectorstore.embeddings)
        self.chains = {
            p: ChatPromptTemplate.from_messages([("system", sys), ("human", "{user}")])
            | chat_model
            | StrOutputParser()
            for p, sys in prompts.items()
        }

    def candidates(self, question: str, k: int) -> list[Chunk]:
        return [_to_chunk(d, r) for r, d in enumerate(self.vectorstore.similarity_search(question, k=k))]

    def select(self, question: str, candidates: list[Chunk]) -> list[Chunk]:
        return run_selector(question, candidates, self.selector, self.embedder)

    def answer(self, question: str, chunks: list[Chunk], persona: str) -> str:
        return self.chains[persona].invoke({"user": user_message(question, format_context(chunks))})
