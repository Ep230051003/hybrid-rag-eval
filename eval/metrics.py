from statistics import median
from typing import Sequence


def is_chunk_relevant(
    doc_name: str,
    page_number: int,
    expected_doc: str | None,
    expected_pages: Sequence[int] | None = None,
) -> bool:
    """Return True if a retrieved chunk matches the ground-truth doc (and page, if specified)."""
    if not expected_doc or doc_name != expected_doc:
        return False
    if expected_pages:
        return page_number in expected_pages
    return True


def first_relevant_rank(
    retrieved: Sequence[tuple[str, int]],
    expected_doc: str | None,
    expected_pages: Sequence[int] | None = None,
) -> int | None:
    """Return 1-indexed rank of the first relevant chunk, or None if not found."""
    for rank, (doc_name, page_number) in enumerate(retrieved, start=1):
        if is_chunk_relevant(doc_name, page_number, expected_doc, expected_pages):
            return rank
    return None


def hit_at_k(
    retrieved: Sequence[tuple[str, int]],
    expected_doc: str | None,
    expected_pages: Sequence[int] | None,
    k: int,
) -> float:
    rank = first_relevant_rank(retrieved[:k], expected_doc, expected_pages)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(
    retrieved: Sequence[tuple[str, int]],
    expected_doc: str | None,
    expected_pages: Sequence[int] | None,
) -> float:
    rank = first_relevant_rank(retrieved, expected_doc, expected_pages)
    return (1.0 / rank) if rank is not None else 0.0


def abstention_accuracy(pairs: Sequence[tuple[bool, bool]]) -> float:
    """Compute fraction of (expected_unanswerable, predicted_abstained) exact matches."""
    if not pairs:
        return 0.0
    correct = sum(1 for expected, predicted in pairs if expected == predicted)
    return correct / len(pairs)


def median_latency(latencies_ms: Sequence[float]) -> float:
    if not latencies_ms:
        return 0.0
    return float(median(latencies_ms))