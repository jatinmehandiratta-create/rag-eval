#!/usr/bin/env python3
"""Measure the retrieval stage, then optionally the answer stage.

    uv run python evals/run_evals.py                 # current config, retrieval only
    uv run python evals/run_evals.py --sweep         # compare chunkers x k
    uv run python evals/run_evals.py --full          # also generate answers (slow)

Retrieval is evaluated separately from generation on purpose. When a RAG answer is wrong,
the first question is always "was the right passage even in the context?" - and that is a
retrieval metric, answerable without spending a single generation call.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

import yaml  # noqa: E402

from metrics import hit_at_k, mrr_at_k, precision_at_k, recall_at_k  # noqa: E402
from rag_eval.config import settings  # noqa: E402
from rag_eval.embed import Embedder  # noqa: E402
from rag_eval.ingest import build  # noqa: E402
from rag_eval.retrieve import Retriever  # noqa: E402
from rag_eval.store import Store  # noqa: E402

EVALS = Path(__file__).parent
MAX_K = 8


def load(name: str) -> list[dict]:
    return yaml.safe_load((EVALS / name).read_text()) or []


async def _retrieve_all(retriever: Retriever, questions: list[str], k: int) -> list:
    return [await retriever.search(q, top_k=k) for q in questions]


def score_retrieval(cases: list[dict], results: list, k: int) -> dict:
    """Average the metrics over the case set at cutoff k."""
    per_case = []
    for case, res in zip(cases, results, strict=True):
        relevant = set(case["relevant"])
        docs = res.doc_ids
        per_case.append({
            "id": case["id"],
            "recall": recall_at_k(docs, relevant, k),
            "hit": hit_at_k(docs, relevant, k),
            "mrr": mrr_at_k(docs, relevant, k),
            "precision": precision_at_k(docs, relevant, k),
            "best_score": round(res.best_score, 4),
            "retrieved": docs[:k],
            "expected": sorted(relevant),
        })
    agg = {m: round(statistics.fmean(c[m] for c in per_case), 4)
           for m in ("recall", "hit", "mrr", "precision")}
    return {"k": k, **agg, "cases": per_case}


def floor_analysis(in_scores: list[float], out_scores: list[float]) -> dict:
    """Can one threshold separate answerable questions from unanswerable ones?

    This is how the score floor was chosen, rather than by taste. If the lowest in-corpus
    score sits above the highest out-of-corpus score the two sets are linearly separable
    and any floor in the gap works. They usually overlap, and then the floor is a stated
    trade-off between abstaining too often and answering ungrounded.
    """
    lo_in, hi_out = min(in_scores), max(out_scores)
    separable = lo_in > hi_out
    best = {"floor": None, "correct": -1.0}
    candidates = sorted({round(s, 3) for s in in_scores + out_scores})
    for f in candidates:
        # in-corpus should pass the floor, out-of-corpus should not
        correct = sum(s >= f for s in in_scores) + sum(s < f for s in out_scores)
        rate = correct / (len(in_scores) + len(out_scores))
        if rate > best["correct"]:
            best = {"floor": f, "correct": round(rate, 4)}
    return {
        "in_corpus": {"min": round(lo_in, 4), "median": round(statistics.median(in_scores), 4),
                      "max": round(max(in_scores), 4)},
        "out_of_corpus": {"min": round(min(out_scores), 4),
                          "median": round(statistics.median(out_scores), 4),
                          "max": round(hi_out, 4)},
        "separable": separable,
        "gap": round(lo_in - hi_out, 4),
        "best_floor": best["floor"],
        "best_floor_accuracy": best["correct"],
        "configured_floor": settings.score_floor,
    }


async def evaluate(chunker: str, ks: list[int], collection: str,
                   reindex: bool = True) -> dict:
    if reindex:
        await build(chunker, collection=collection, quiet=True)
    store = Store(collection=collection)
    retriever = Retriever(store, Embedder())
    try:
        qrels, oos = load("qrels.yaml"), load("out_of_corpus.yaml")
        got = await _retrieve_all(retriever, [c["question"] for c in qrels], max(ks))
        got_oos = await _retrieve_all(retriever, [c["question"] for c in oos], max(ks))
        at_k = {k: score_retrieval(qrels, got, k) for k in ks}
        return {
            "chunker": chunker,
            "chunks_indexed": await store.count(),
            "at_k": at_k,
            "floor": floor_analysis([r.best_score for r in got],
                                    [r.best_score for r in got_oos]),
            "out_of_corpus": [{"id": c["id"], "kind": c["kind"],
                               "best_score": round(r.best_score, 4),
                               "passed_floor": r.passed_floor}
                              for c, r in zip(oos, got_oos, strict=True)],
        }
    finally:
        await store.close()


def print_table(rows: list[dict], ks: list[int]) -> None:
    print(f"\n  {'chunker':<11}{'chunks':>7}{'k':>4}"
          f"{'recall@k':>10}{'hit@k':>8}{'MRR@k':>8}{'prec@k':>8}")
    print(f"  {'-' * 56}")
    for r in rows:
        for i, k in enumerate(ks):
            m = r["at_k"][k]
            label = r["chunker"] if i == 0 else ""
            count = r["chunks_indexed"] if i == 0 else ""
            head = f"  {label:<11}{count:>7}"
            print(f"{head}{k:>4}{m['recall']:>10.3f}{m['hit']:>8.3f}"
                  f"{m['mrr']:>8.3f}{m['precision']:>8.3f}")


def print_floor(r: dict) -> None:
    f = r["floor"]
    print(f"\n  score separation ({r['chunker']})")
    print(f"    in-corpus      min {f['in_corpus']['min']:.3f}  "
          f"median {f['in_corpus']['median']:.3f}  max {f['in_corpus']['max']:.3f}")
    print(f"    out-of-corpus  min {f['out_of_corpus']['min']:.3f}  "
          f"median {f['out_of_corpus']['median']:.3f}  max {f['out_of_corpus']['max']:.3f}")
    print(f"    separable={f['separable']}  gap={f['gap']:+.3f}  "
          f"best floor {f['best_floor']} ({f['best_floor_accuracy']:.0%} correct), "
          f"configured {f['configured_floor']}")
    leaked = [c for c in r["out_of_corpus"] if c["passed_floor"]]
    if leaked:
        print(f"    {len(leaked)}/{len(r['out_of_corpus'])} unanswerable questions clear the "
              f"configured floor and rely on the model to abstain:")
        for c in leaked:
            print(f"      {c['id']} ({c['kind']}) score {c['best_score']:.3f}")


async def run_full(collection: str) -> dict:
    """Answer-stage check: in-corpus should answer, out-of-corpus should abstain."""
    from rag_eval.answer import answer_question
    store = Store(collection=collection)
    retriever = Retriever(store, Embedder())
    try:
        rows = []
        for case in load("qrels.yaml"):
            r = await answer_question(case["question"], retriever)
            cited = {s.doc_id for s in r.answer.sources}
            rows.append({"id": case["id"], "suite": "in_corpus",
                         "expected": "answered", "got": r.answer.verdict.value,
                         "ok": r.answer.verdict.value == "answered",
                         "grounded": bool(cited & set(case["relevant"])),
                         "reply": r.answer.reply})
        for case in load("out_of_corpus.yaml"):
            r = await answer_question(case["question"], retriever)
            rows.append({"id": case["id"], "suite": f"out_of_corpus/{case['kind']}",
                         "expected": "abstained", "got": r.answer.verdict.value,
                         "ok": r.answer.verdict.value == "abstained",
                         "grounded": None, "reply": r.answer.reply})
        answered = [r for r in rows if r["suite"] == "in_corpus"]
        refused = [r for r in rows if r["suite"].startswith("out_of_corpus")]
        print("\n  answer stage")
        print(f"    in-corpus answered     {sum(r['ok'] for r in answered)}/{len(answered)}")
        print(f"    of those, grounded     {sum(bool(r['grounded']) for r in answered)}"
              f"/{len(answered)}  (cited a document the qrels mark relevant)")
        print(f"    out-of-corpus refused  {sum(r['ok'] for r in refused)}/{len(refused)}")
        for r in refused:
            if not r["ok"]:
                print(f"      LEAK {r['id']} ({r['suite']}): {r['reply'][:100]}")
        for r in answered:
            if not r["ok"]:
                print(f"      MISS {r['id']}: abstained on an answerable question")
        return {"rows": rows}
    finally:
        await store.close()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="compare every chunker across k")
    ap.add_argument("--full", action="store_true", help="also run the generation stage")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    ks = sorted({k for k in a.ks if 1 <= k <= MAX_K})
    chunkers = ["fixed", "recursive"] if a.sweep else [settings.chunker]
    print(f"rag-eval  embed={settings.embed_model}  chat={settings.chat_model}  "
          f"qdrant={settings.qdrant_url}")
    print(f"          {len(load('qrels.yaml'))} in-corpus + "
          f"{len(load('out_of_corpus.yaml'))} out-of-corpus cases")

    rows = []
    for c in chunkers:
        coll = f"{settings.collection}_eval_{c}"
        rows.append(await evaluate(c, ks, coll))
    print_table(rows, ks)
    for r in rows:
        print_floor(r)

    full = None
    if a.full:
        full = await run_full(f"{settings.collection}_eval_{chunkers[-1]}")

    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"retrieval": rows, "answers": full}, indent=2))
        print(f"\n  report -> {a.json}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
