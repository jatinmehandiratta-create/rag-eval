"""Metrics decide what this project claims, so they are pinned by hand-checked cases."""
from metrics import hit_at_k, mrr_at_k, precision_at_k, recall_at_k

RANKED = ["webhooks", "rate-limits", "auth-oauth", "ingest-batch"]


def test_recall_counts_relevant_found():
    assert recall_at_k(RANKED, {"webhooks"}, 1) == 1.0
    assert recall_at_k(RANKED, {"auth-oauth"}, 1) == 0.0
    assert recall_at_k(RANKED, {"auth-oauth"}, 4) == 1.0


def test_recall_with_two_relevant_docs():
    """The q20 shape: an answer spanning two documents."""
    assert recall_at_k(RANKED, {"webhooks", "auth-oauth"}, 2) == 0.5
    assert recall_at_k(RANKED, {"webhooks", "auth-oauth"}, 3) == 1.0


def test_hit_is_binary():
    assert hit_at_k(RANKED, {"webhooks", "auth-oauth"}, 2) == 1.0
    assert hit_at_k(RANKED, {"support-tiers"}, 4) == 0.0


def test_mrr_rewards_rank_one():
    assert mrr_at_k(RANKED, {"webhooks"}, 4) == 1.0
    assert mrr_at_k(RANKED, {"rate-limits"}, 4) == 0.5
    assert round(mrr_at_k(RANKED, {"auth-oauth"}, 4), 4) == 0.3333


def test_mrr_respects_the_cutoff():
    assert mrr_at_k(RANKED, {"ingest-batch"}, 2) == 0.0


def test_precision_falls_as_k_grows():
    """The cost of a bigger k: the same single hit, diluted by distractors."""
    assert precision_at_k(RANKED, {"webhooks"}, 1) == 1.0
    assert precision_at_k(RANKED, {"webhooks"}, 4) == 0.25


def test_empty_relevant_set_is_zero_not_a_crash():
    assert recall_at_k(RANKED, set(), 4) == 0.0


def test_no_retrieval_scores_zero():
    assert recall_at_k([], {"webhooks"}, 4) == 0.0
    assert mrr_at_k([], {"webhooks"}, 4) == 0.0
    assert hit_at_k([], {"webhooks"}, 4) == 0.0
