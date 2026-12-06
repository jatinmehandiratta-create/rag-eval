"""Shared doubles. Keeping them here means the retrieval and answer tests exercise the
same fake store rather than two subtly different ones."""


class FakeStore:
    def __init__(self, hits):
        self._hits = hits

    async def search(self, vector, limit):
        return self._hits[:limit]

    async def count(self):
        return len(self._hits)


class FakeEmbedder:
    model = "fake"

    async def embed_one(self, text):
        return [0.0] * 768

    async def embed(self, texts, batch=32):
        return [[0.0] * 768 for _ in texts]


def hit(doc_id, score, n=1):
    return {"doc_id": doc_id, "chunk_id": f"{doc_id}#{n}", "heading": "", "text": "t",
            "score": score}
