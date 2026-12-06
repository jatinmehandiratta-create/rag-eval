"""Both abstain paths, without touching a model.

There are two, and they fail for different reasons: the floor catches questions whose
nearest neighbour is far away, and the model catches questions whose neighbours are close
but do not actually contain the answer. The eval run shows the second path is not
optional - 2 of 8 unanswerable questions clear the floor.
"""
from fakes import FakeEmbedder, FakeStore, hit
from rag_eval import answer as answer_mod
from rag_eval.answer import ABSTAIN_SENTINEL, _context, answer_question
from rag_eval.retrieve import Retriever
from rag_eval.schema import Verdict


def retriever(hits, floor=0.57):
    return Retriever(FakeStore(hits), FakeEmbedder(), top_k=4, score_floor=floor)


async def test_floor_abstains_without_calling_the_model(monkeypatch):
    """A cheap guard must stay cheap: no generation call when nothing cleared the floor."""
    called = False

    async def boom(*a, **k):
        nonlocal called
        called = True
        return "should not be reached"

    monkeypatch.setattr(answer_mod, "generate", boom)
    r = await answer_question("weather?", retriever([hit("webhooks", 0.33)]))
    assert r.answer.verdict is Verdict.ABSTAINED
    assert r.answer.sources == []
    assert called is False
    assert r.retrieval.passed_floor is False


async def test_model_sentinel_abstains_even_when_the_floor_passed(monkeypatch):
    async def insufficient(*a, **k):
        return ABSTAIN_SENTINEL

    monkeypatch.setattr(answer_mod, "generate", insufficient)
    r = await answer_question("SAML?", retriever([hit("auth-oauth", 0.62)]))
    assert r.answer.verdict is Verdict.ABSTAINED
    assert r.answer.sources == []
    assert r.retrieval.passed_floor is True, "this is the second line of defence, not the first"


async def test_sentinel_is_detected_inside_surrounding_prose(monkeypatch):
    async def chatty(*a, **k):
        return f"Hmm. {ABSTAIN_SENTINEL.lower()} - nothing here covers it."

    monkeypatch.setattr(answer_mod, "generate", chatty)
    r = await answer_question("q", retriever([hit("auth-oauth", 0.62)]))
    assert r.answer.verdict is Verdict.ABSTAINED


async def test_good_answer_carries_its_sources(monkeypatch):
    async def ok(*a, **k):
        return "Four retries, at 1, 5, 25 and 125 minutes [1]."

    monkeypatch.setattr(answer_mod, "generate", ok)
    r = await answer_question("retries?", retriever([hit("webhooks", 0.84)]))
    assert r.answer.verdict is Verdict.ANSWERED
    assert [s.doc_id for s in r.answer.sources] == ["webhooks"]
    assert r.retrieval.best_score == 0.84
    assert r.retrieval.score_floor == 0.57


def test_context_is_numbered_from_one_so_citations_line_up():
    ctx = _context([hit("webhooks", 0.9), hit("rate-limits", 0.8)])
    assert ctx.startswith("[1] (webhooks")
    assert "[2] (rate-limits" in ctx
    assert "[0]" not in ctx
