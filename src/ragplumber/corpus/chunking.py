"""Text splitters: a dependency-free recursive character splitter (the same idea as LangChain's
RecursiveCharacterTextSplitter), and LangChain's own splitter when exact parity with a LangChain build matters."""

from __future__ import annotations

from collections.abc import Callable

SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def _split(text: str, size: int, seps: tuple[str, ...]) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s and s in text), "")
    if not sep:
        return [text[i : i + size] for i in range(0, len(text), size)]
    rest = seps[seps.index(sep) + 1 :]
    parts = text.split(sep)
    out: list[str] = []
    for i, p in enumerate(parts):
        p = p + (sep if i < len(parts) - 1 else "")
        out.extend([p] if len(p) <= size else _split(p, size, rest))
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks, cur, cur_len = [], [], 0
    for p in pieces:
        if cur and cur_len + len(p) > size:
            chunks.append("".join(cur).strip())
            while cur and (cur_len > overlap or cur_len + len(p) > size):
                cur_len -= len(cur.pop(0))
        cur.append(p)
        cur_len += len(p)
    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]


def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    if overlap >= size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    return _merge(_split(text, size, SEPARATORS), size, overlap)


def langchain_split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """LangChain's RecursiveCharacterTextSplitter with the same separators (needs langchain-text-splitters)."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as e:  # pragma: no cover
        raise ImportError('chunking.splitter "langchain" needs: pip install "rag-plumber[genai-rag]"') from e
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=list(SEPARATORS)
    )
    return splitter.split_text(text)


def splitter_fn(name: str) -> Callable[[str, int, int], list[str]]:
    if name == "builtin":
        return split_text
    if name == "langchain":
        return langchain_split_text
    raise ValueError(f"unknown splitter {name!r} (builtin | langchain)")
