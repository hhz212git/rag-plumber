"""Core data types shared by every module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

_CHUNK_FIELDS = ("doc_id", "chunk_id", "text", "source", "index")


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document.

    ``index`` is the chunk's position inside its document (``-1`` when unknown); it is what the
    neighbour checks use to find adjacent chunks.
    """

    doc_id: str
    chunk_id: str
    text: str
    source: str = ""
    index: int = -1

    def to_record(self) -> dict:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict) -> Chunk:
        return cls(**{k: record[k] for k in _CHUNK_FIELDS if k in record})


@dataclass
class Question:
    """A question with one gold answer per persona.

    ``reference`` names the persona whose gold answer is the most complete; it is used for
    answer-claim correctness and chunk relevance.
    """

    qid: str
    question: str
    gold: dict[str, str]
    reference: str = ""
    evidence: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.gold:
            raise ValueError(f"question {self.qid}: 'gold' needs at least one persona")
        if not self.reference:
            self.reference = next(iter(self.gold))
        if self.reference not in self.gold:
            raise ValueError(f"question {self.qid}: reference persona {self.reference!r} has no gold answer")

    @property
    def personas(self) -> list[str]:
        return list(self.gold)

    @property
    def reference_answer(self) -> str:
        return self.gold[self.reference]


def claim_id(qid: str, persona: str, i: int) -> str:
    return f"{qid}:{persona}:{i}"
