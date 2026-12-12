"""Corpus loaders. Every loader returns documents; ``chunk_documents`` turns them into indexed chunks."""

from __future__ import annotations

from pathlib import Path

from ..config import CorpusCfg
from ..io import read_jsonl
from ..types import Chunk
from .chunking import split_text


def load_folder(path: str | Path) -> list[dict]:
    """Every ``.txt`` and ``.md`` file under ``path`` is one document; its id is the relative path."""
    root = Path(path)
    docs = []
    for f in sorted(root.rglob("*")):
        if f.suffix in {".txt", ".md"} and f.is_file():
            docs.append(
                {
                    "doc_id": str(f.relative_to(root)),
                    "text": f.read_text(encoding="utf-8"),
                    "source": "folder",
                }
            )
    return docs


def load_docs_jsonl(path: str | Path) -> list[dict]:
    """One ``{"doc_id", "text", "source"?}`` per line (what ``ragplumber prepare qasper`` writes)."""
    return [
        {"doc_id": str(r["doc_id"]), "text": r["text"], "source": r.get("source", "")}
        for r in read_jsonl(path)
    ]


def chunk_documents(docs: list[dict], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    chunks = []
    for d in docs:
        for i, text in enumerate(split_text(d["text"], size, overlap)):
            chunks.append(Chunk(d["doc_id"], f"{d['doc_id']}#{i}", text, d.get("source", ""), i))
    return chunks


def load_corpus(cfg: CorpusCfg, base: Path) -> list[Chunk]:
    if cfg.loader == "toy":
        from ..toy import CHUNKS

        return list(CHUNKS)
    if not cfg.path:
        raise ValueError("corpus.path is required for this loader")
    path = Path(cfg.path) if Path(cfg.path).is_absolute() else base / cfg.path
    if cfg.loader == "folder":
        docs = load_folder(path)
    elif cfg.loader in {"jsonl", "qasper"}:
        docs = load_docs_jsonl(path)
    else:
        raise ValueError(f"unknown corpus loader {cfg.loader!r}")
    if not docs:
        raise ValueError(f"no documents found at {path}")
    return chunk_documents(docs, cfg.chunking.size, cfg.chunking.overlap)
