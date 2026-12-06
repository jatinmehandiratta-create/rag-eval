"""The score floor, tested against a fake store.

A vector search never says "no match" - it always returns its k nearest neighbours. These
tests pin the layer that turns a weak match into an abstention, which is the single most
load-bearing piece of logic in the project.
"""
import pytest

from fakes import FakeEmbedder, FakeStore, hit
from rag_eval.retrieve import Retriever


def make(hits, floor=0.57, k=4):
    return Retriever(FakeStore(hits), FakeEmbedder(), top_k=k, score_floor=floor)


async def test_strong_match_passes_the_floor():
    r = await make([hit("webhooks", 0.84)]).search("q")
    assert r.passed_floor is True
    assert r.best_score == 0.84


async def test_weak_match_fails_the_floor():
    """The out-of-corpus path: neighbours exist, none of them close enough."""
    r = await make([hit("webhooks", 0.41), hit("rate-limits", 0.39)]).search("q")
    assert r.passed_floor is False


async def test_floor_is_inclusive_at_the_boundary():
    assert (await make([hit("d", 0.57)]).search("q")).passed_floor is True
    assert (await make([hit("d", 0.5699)]).search("q")).passed_floor is False


async def test_empty_index_abstains_rather_than_crashing():
    r = await make([]).search("q")
    assert r.passed_floor is False
    assert r.best_score == 0.0
    assert r.doc_ids == []


async def test_doc_ids_are_deduplicated_but_keep_rank_order():
    """Two chunks from one document is one document retrieved, not two."""
    r = await make([hit("webhooks", 0.9, 1), hit("webhooks", 0.88, 2),
                    hit("rate-limits", 0.7, 1)]).search("q")
    assert r.doc_ids == ["webhooks", "rate-limits"]


async def test_top_k_argument_overrides_the_default():
    hits = [hit(f"d{i}", 0.9 - i / 100) for i in range(8)]
    assert len((await make(hits, k=4).search("q", top_k=2)).hits) == 2
    assert len((await make(hits, k=4).search("q")).hits) == 4


@pytest.mark.parametrize("floor,expected", [(0.0, True), (0.5, True), (0.99, False)])
async def test_floor_is_configurable(floor, expected):
    r = await make([hit("d", 0.6)], floor=floor).search("q")
    assert r.passed_floor is expected
