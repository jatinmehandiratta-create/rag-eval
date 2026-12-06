from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .config import settings
from .embed import Embedder
from .retrieve import Retriever
from .schema import Query, Reply
from .store import Store

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = Store()
    state["store"] = store
    state["retriever"] = Retriever(store, Embedder())
    yield
    await store.close()


app = FastAPI(title="rag-eval", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    """Three states, not two.

    A collection that does not exist yet is `empty` - the expected state of a freshly
    started stack before ingest, and not something to page anyone about. `degraded` is
    reserved for the store being genuinely unreachable.
    """
    try:
        indexed = await state["store"].count()
    except Exception as e:  # noqa: BLE001 - health must report the failure, not raise it
        missing = "doesn't exist" in str(e) or "Not found" in str(e)
        if missing:
            return {"status": "empty", "indexed_chunks": 0,
                    "collection": settings.collection,
                    "hint": "run: python -m rag_eval.ingest"}
        return {"status": "degraded", "error": f"{type(e).__name__}: {e}",
                "indexed_chunks": None}
    return {
        "status": "ok" if indexed else "empty",
        "indexed_chunks": indexed,
        "collection": settings.collection,
        "chunker": settings.chunker,
        "embed_model": settings.embed_model,
        "chat_model": settings.chat_model,
        "top_k": settings.top_k,
        "score_floor": settings.score_floor,
    }


@app.post("/search")
async def search(q: Query):
    """Retrieval only, no generation. The endpoint you actually debug with."""
    r = await state["retriever"].search(q.question, top_k=q.top_k)
    return {
        "passed_floor": r.passed_floor,
        "best_score": round(r.best_score, 4),
        "score_floor": state["retriever"].score_floor,
        "hits": [{"doc_id": h["doc_id"], "chunk_id": h["chunk_id"],
                  "heading": h.get("heading", ""), "score": round(h["score"], 4)}
                 for h in r.hits],
    }


@app.post("/ask", response_model=Reply)
async def ask(q: Query):
    from .answer import answer_question
    if not await state["store"].count():
        raise HTTPException(503, "index is empty; run python -m rag_eval.ingest")
    return await answer_question(q.question, state["retriever"], top_k=q.top_k)
