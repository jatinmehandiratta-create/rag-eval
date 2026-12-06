"""Retrieval, with an explicit floor.

The floor is the whole reason this module exists separately from the store. A vector search
always returns its k nearest neighbours - it has no concept of "nothing here matches". Ask a
documentation corpus about the weather and it will hand back the four least-unrelated
chunks with a straight face. The floor is what turns that into an abstention.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import settings
from .embed import Embedder
from .store import Store


@dataclass
class Retrieved:
    hits: list[dict]
    best_score: float
    passed_floor: bool

    @property
    def doc_ids(self) -> list[str]:
        """Ranked, de-duplicated. Two chunks from one document is one document retrieved."""
        seen: list[str] = []
        for h in self.hits:
            if h["doc_id"] not in seen:
                seen.append(h["doc_id"])
        return seen


class Retriever:
    def __init__(self, store: Store, embedder: Embedder,
                 top_k: int | None = None, score_floor: float | None = None):
        self._store = store
        self._embedder = embedder
        self.top_k = top_k if top_k is not None else settings.top_k
        self.score_floor = score_floor if score_floor is not None else settings.score_floor

    async def search(self, question: str, top_k: int | None = None) -> Retrieved:
        k = top_k or self.top_k
        vector = await self._embedder.embed_one(question)
        hits = await self._store.search(vector, limit=k)
        best = hits[0]["score"] if hits else 0.0
        return Retrieved(hits=hits, best_score=best, passed_floor=best >= self.score_floor)
