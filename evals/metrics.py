"""Retrieval metrics.

Deliberately written out rather than imported. Each one is four lines, and a reader of this
repo should be able to see exactly what is being claimed.
"""
from __future__ import annotations


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant documents that appear in the top k.

    This is the metric that matters most for RAG: if the right document is not in the
    context window, no amount of prompting will recover the answer.
    """
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant document is in the top k. The 'did it work at all' metric."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def mrr_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Reciprocal of the rank of the first relevant document; rewards ranking it first."""
    for i, doc in enumerate(retrieved[:k], start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the top k that is relevant. Low precision means a context window
    padded with distractors, which costs tokens and invites ungrounded answers."""
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k
