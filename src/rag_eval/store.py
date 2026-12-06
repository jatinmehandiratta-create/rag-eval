"""Qdrant wrapper. Thin on purpose - the interesting logic is in retrieval and evaluation."""
from __future__ import annotations

import uuid

from qdrant_client import AsyncQdrantClient, models

from .chunking import Chunk
from .config import settings
from .embed import EMBED_DIM


class Store:
    def __init__(self, url: str | None = None, collection: str | None = None):
        self._client = AsyncQdrantClient(url=url or settings.qdrant_url)
        self.collection = collection or settings.collection

    async def reset(self, dim: int = EMBED_DIM) -> None:
        """Recreate the collection. Ingest is not incremental; a corpus or chunker change
        invalidates every vector, so rebuilding is the honest operation."""
        await self._client.delete_collection(self.collection)
        await self._client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                vector=v,
                payload={"doc_id": c.doc_id, "chunk_id": c.chunk_id,
                         "heading": c.heading, "text": c.text},
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        await self._client.upsert(collection_name=self.collection, points=points)
        return len(points)

    async def search(self, vector: list[float], limit: int) -> list[dict]:
        res = await self._client.query_points(
            collection_name=self.collection, query=vector, limit=limit, with_payload=True
        )
        return [{**p.payload, "score": p.score} for p in res.points]

    async def count(self) -> int:
        return (await self._client.count(self.collection, exact=True)).count

    async def close(self) -> None:
        await self._client.close()
