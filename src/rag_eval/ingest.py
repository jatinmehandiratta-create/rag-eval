"""Build the index: read the corpus, chunk it, embed it, upsert it.

    uv run python -m rag_eval.ingest --chunker recursive
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .chunking import CHUNKERS, chunk
from .config import settings
from .embed import EMBED_DIM, Embedder
from .store import Store

CORPUS = Path(__file__).resolve().parents[2] / "corpus"


def load_corpus(path: Path = CORPUS) -> dict[str, str]:
    docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(path.glob("*.md"))}
    if not docs:
        raise SystemExit(f"no .md files in {path}")
    return docs


async def build(strategy: str, collection: str | None = None, quiet: bool = False) -> int:
    chunks = [c for doc_id, text in load_corpus().items() for c in chunk(doc_id, text, strategy)]
    embedder = Embedder()
    vectors = await embedder.embed([c.embed_text for c in chunks])
    if vectors and len(vectors[0]) != EMBED_DIM:
        raise SystemExit(f"expected {EMBED_DIM}-dim vectors, got {len(vectors[0])}; "
                         f"check RAG_EMBED_MODEL")
    store = Store(collection=collection)
    try:
        await store.reset()
        n = await store.upsert(chunks, vectors)
    finally:
        await store.close()
    if not quiet:
        docs = len({c.doc_id for c in chunks})
        avg = sum(len(c.text) for c in chunks) / len(chunks)
        print(f"indexed {n} chunks from {docs} docs  chunker={strategy}  "
              f"avg {avg:.0f} chars  collection={collection or settings.collection}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunker", default=settings.chunker, choices=sorted(CHUNKERS))
    ap.add_argument("--collection", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    asyncio.run(build(a.chunker, a.collection, a.quiet))


if __name__ == "__main__":
    main()
