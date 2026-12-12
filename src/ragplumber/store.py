"""A small in-memory vector store with neighbour lookup."""

from __future__ import annotations

import numpy as np

from .types import Chunk


class InMemoryStore:
    def __init__(self, chunks: list[Chunk], embedder, batch_size: int = 256):
        if not chunks:
            raise ValueError("the store needs at least one chunk")
        self.chunks = list(chunks)
        self.embedder = embedder
        vecs = [
            embedder.embed([c.text for c in self.chunks[i : i + batch_size]])
            for i in range(0, len(chunks), batch_size)
        ]
        self.matrix = np.vstack(vecs).astype(np.float32)
        self._pos = {(c.doc_id, c.index): i for i, c in enumerate(self.chunks)}

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, text: str, k: int) -> list[Chunk]:
        q = self.embedder.embed([text])[0]
        scores = self.matrix @ q
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, k - 1)[:k]
        order = sorted(top.tolist(), key=lambda i: (-float(scores[i]), i))
        return [self.chunks[i] for i in order]

    def neighbours(self, chunk: Chunk) -> list[Chunk]:
        out = []
        for j in (chunk.index - 1, chunk.index + 1):
            i = self._pos.get((chunk.doc_id, j))
            if i is not None:
                out.append(self.chunks[i])
        return out
