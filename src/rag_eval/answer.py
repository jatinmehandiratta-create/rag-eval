"""Generation over retrieved context."""
from __future__ import annotations

import httpx

from .config import settings
from .retrieve import Retrieved, Retriever
from .schema import Answer, Reply, RetrievalDebug, Source, Verdict

SYSTEM = """You answer questions using only the numbered context passages supplied below.

Rules:
1. If the passages contain the answer, give it, and cite the passage numbers you used
   like [1] or [2]. Answering from the passages is the expected outcome.
2. The passages may settle a question by describing the arrangement rather than by
   answering its exact wording, including when the question is phrased in the negative.
   One step of reasoning from what they state is allowed, and expected.
3. If the passages do not contain the answer, reply with exactly: INSUFFICIENT_CONTEXT
   Do not guess, and do not fill a gap from general knowledge. A question about a feature,
   figure or integration the passages never mention is always INSUFFICIENT_CONTEXT.
4. Never state a number, limit, version or guarantee that is not written in the passages.
   Numbers are the thing most often invented, so quote them, do not recall them.
5. Be brief. Two or three sentences.
"""

ABSTAIN_SENTINEL = "INSUFFICIENT_CONTEXT"


def _context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({h['doc_id']} - {h.get('heading') or 'intro'})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )


async def generate(question: str, hits: list[dict], timeout: float = 180.0) -> str:
    prompt = f"Context passages:\n\n{_context(hits)}\n\nQuestion: {question}"
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(
            f"{settings.ollama_url.rstrip('/')}/api/generate",
            json={"model": settings.chat_model, "prompt": prompt, "system": SYSTEM,
                  "stream": False, "options": {"temperature": 0.0}},
        )
        r.raise_for_status()
        return r.json()["response"].strip()


def _debug(r: Retrieved, k: int, floor: float) -> RetrievalDebug:
    return RetrievalDebug(
        top_k=k, score_floor=floor, best_score=round(r.best_score, 4),
        considered=[h["chunk_id"] for h in r.hits], passed_floor=r.passed_floor,
        chunker=settings.chunker, embed_model=settings.embed_model,
        chat_model=settings.chat_model,
    )


async def answer_question(question: str, retriever: Retriever,
                          top_k: int | None = None) -> Reply:
    k = top_k or retriever.top_k
    r = await retriever.search(question, top_k=k)
    debug = _debug(r, k, retriever.score_floor)

    # Cheap guard first: if nothing cleared the floor, do not spend a generation call.
    if not r.passed_floor:
        return Reply(
            answer=Answer(
                verdict=Verdict.ABSTAINED,
                reply=("Nothing in the corpus matches that closely enough to answer from "
                       f"(best similarity {r.best_score:.2f}, floor {retriever.score_floor:.2f})."),
                sources=[],
            ),
            retrieval=debug,
        )

    text = await generate(question, r.hits)

    # The model is the second line of defence: it can still see that passages which
    # cleared the floor do not actually contain the answer.
    if ABSTAIN_SENTINEL in text.upper():
        return Reply(
            answer=Answer(
                verdict=Verdict.ABSTAINED,
                reply="The retrieved passages do not contain enough to answer that.",
                sources=[],
            ),
            retrieval=debug,
        )

    return Reply(
        answer=Answer(
            verdict=Verdict.ANSWERED,
            reply=text,
            sources=[Source(doc_id=h["doc_id"], chunk_id=h["chunk_id"],
                            heading=h.get("heading", ""), score=round(h["score"], 4),
                            text=h["text"]) for h in r.hits],
        ),
        retrieval=debug,
    )
