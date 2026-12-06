"""Embeddings via Ollama's /api/embed, which takes a batch and returns one vector each."""
from __future__ import annotations

import httpx

from .config import settings

EMBED_DIM = 768  # nomic-embed-text; asserted at ingest so a model swap fails loudly


class Embedder:
    def __init__(self, model: str | None = None, url: str | None = None, timeout: float = 120.0):
        self.model = model or settings.embed_model
        self._url = (url or settings.ollama_url).rstrip("/")
        self._timeout = timeout

    async def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for i in range(0, len(texts), batch):
                r = await client.post(
                    f"{self._url}/api/embed",
                    json={"model": self.model, "input": texts[i : i + batch]},
                )
                r.raise_for_status()
                out.extend(r.json()["embeddings"])
        return out

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]
