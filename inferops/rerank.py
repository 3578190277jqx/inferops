from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

from inferops.index import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    rank_before: int


def rerank(
    question: str,
    candidates: Sequence[Chunk],
    score_pairs: Callable[[list[tuple[str, str]]], Sequence[float]],
) -> list[ScoredChunk]:
    if not candidates:
        return []

    # Batch the question with each passage so the model can compare them together.
    pairs = [(question, chunk.text) for chunk in candidates]
    scores = score_pairs(pairs)
    if len(scores) != len(candidates):
        raise ValueError("reranker must return one score per candidate")

    # Keep the original Chunk so its citation still points to the indexed text.
    ordered = []
    for position, (chunk, raw_score) in enumerate(zip(candidates, scores, strict=True), 1):
        score = float(raw_score)
        if not isfinite(score):
            raise ValueError("reranker scores must be finite")
        ordered.append(ScoredChunk(chunk, score, position))
    return sorted(ordered, key=lambda row: row.score, reverse=True)


def first_document_rank(
    candidates: Sequence[Chunk], document: str, *, evidence_text: str | None = None,
) -> int | None:
    return next(
        (
            rank
            for rank, chunk in enumerate(candidates, 1)
            if chunk.document == document and (evidence_text is None or evidence_text in chunk.text)
        ),
        None,
    )


def summarize_ranks(ranks: Sequence[int | None]) -> dict:
    if not ranks:
        raise ValueError("metrics require at least one query")
    found = [rank for rank in ranks if rank is not None]
    return {
        "samples": len(ranks),
        "top1": found.count(1),
        "hits": len(found),
        "mrr": sum(1 / rank for rank in found) / len(ranks),
    }
