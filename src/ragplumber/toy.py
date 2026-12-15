"""A three-question toy corpus where every stage label appears on purpose.

- q1 loses "BART generates..." at consolidation (it is a candidate, but not selected).
- q2 never retrieves "LoRA injects..." (it is in the corpus, not in the candidates).
- q3 retrieves "MMR uses a lambda..." in position 3, but the reader only reads the first two chunks.
- q3 also has a gold claim that is in no document ("introduced in 1998").
"""

from __future__ import annotations

from .embeddings import BowEmbedder
from .pipelines.scripted import ScriptedPipeline
from .pipelines.simple import RuleReader
from .types import Chunk, Question

CHUNKS = [
    Chunk("A", "A#0", "Dense Passage Retriever finds passages for RAG.", "ArXiv", 0),
    Chunk("A", "A#1", "BART generates the final answer in RAG.", "ArXiv", 1),
    Chunk("B", "B#0", "LoRA freezes the pretrained weights.", "ArXiv", 0),
    Chunk("B", "B#1", "LoRA injects low-rank matrices into each layer.", "ArXiv", 1),
    Chunk("C", "C#0", "Paris is the capital of France.", "Wikipedia", 0),
    Chunk("D", "D#0", "MMR penalizes chunks that resemble selected chunks.", "WWW", 0),
    Chunk("D", "D#1", "MMR uses a lambda parameter to trade relevance for diversity.", "WWW", 1),
    Chunk("E", "E#0", "LoRA adapters keep pretrained weights small to store.", "WWW", 0),
]

Q1 = "How does RAG find passages and which model generates the final answer?"
Q2 = "What does LoRA do to the pretrained weights and each layer?"
Q3 = "Which chunks does MMR penalize, and which lambda parameter trades relevance for diversity?"

DATASET = {
    "q1": Question(
        "q1",
        Q1,
        {
            "engineering": "Dense Passage Retriever finds passages for RAG. BART generates the final answer in RAG.",
            "marketing": "RAG finds passages and BART generates the final answer.",
        },
        "engineering",
    ),
    "q2": Question(
        "q2",
        Q2,
        {
            "engineering": "LoRA freezes the pretrained weights. LoRA injects low-rank matrices into each layer."
        },
    ),
    "q3": Question(
        "q3",
        Q3,
        {
            "engineering": "MMR penalizes chunks that resemble selected chunks. "
            "MMR uses a lambda parameter to trade relevance for diversity. MMR was introduced in 1998."
        },
    ),
}

SCRIPT = {
    Q1: (["A#0", "A#1", "C#0"], ["A#0", "C#0"]),
    Q2: (["B#0", "E#0", "D#0"], ["B#0", "E#0"]),
    Q3: (["D#0", "C#0", "D#1"], ["D#0", "C#0", "D#1"]),
}

PERSONAS = ["engineering", "marketing"]


def toy_pipeline(attend: int | None = 2) -> ScriptedPipeline:
    return ScriptedPipeline(
        CHUNKS, SCRIPT, RuleReader(max_sentences={"marketing": 1}, attend=attend), BowEmbedder()
    )


def dataset_rows() -> list[dict]:
    return [
        {"qid": q.qid, "question": q.question, "gold": q.gold, "reference": q.reference}
        for q in DATASET.values()
    ]
