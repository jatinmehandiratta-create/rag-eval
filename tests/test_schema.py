"""The response contract: an answer with no sources must not be representable."""
import pytest
from pydantic import ValidationError

from rag_eval.schema import Answer, Query, Source, Verdict


def src(doc_id="webhooks", score=0.8):
    return Source(doc_id=doc_id, chunk_id=f"{doc_id}#r1", heading="Retry policy",
                  score=score, text="Retries at 1, 5, 25 and 125 minutes.")


def test_answered_with_sources_is_valid():
    a = Answer(verdict=Verdict.ANSWERED, reply="Four retries.", sources=[src()])
    assert a.sources[0].doc_id == "webhooks"


def test_answered_without_sources_is_rejected():
    with pytest.raises(ValidationError, match="requires at least one source"):
        Answer(verdict=Verdict.ANSWERED, reply="Four retries.", sources=[])


def test_abstention_needs_no_sources():
    a = Answer(verdict=Verdict.ABSTAINED, reply="Not in the corpus.", sources=[])
    assert a.sources == []


def test_empty_reply_is_rejected():
    with pytest.raises(ValidationError):
        Answer(verdict=Verdict.ABSTAINED, reply="", sources=[])


def test_query_rejects_empty_and_oversized_k():
    with pytest.raises(ValidationError):
        Query(question="")
    with pytest.raises(ValidationError):
        Query(question="ok", top_k=0)
    with pytest.raises(ValidationError):
        Query(question="ok", top_k=99)
    assert Query(question="ok").top_k is None
