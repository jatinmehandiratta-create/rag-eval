# rag-eval

Retrieval-augmented question answering over a document corpus, where the retrieval stage is
**measured rather than assumed**. FastAPI, Qdrant and local open-weights models, brought up
with one `docker compose` command. No hosted API, no API key, nothing leaves the machine.

Most RAG examples show you a pipeline and leave you to believe it works. The pipeline here
is the uninteresting half. The interesting half is a harness that answers, with numbers,
the question you actually need answered when a RAG system gives a wrong reply:

> **Was the right passage even in the context window?**

That is a retrieval metric, and you can measure it without spending a single generation
call. Until you separate it out, every RAG bug looks like a prompt bug.

---

## Measured results

20 hand-written question/document judgements over a 10-document corpus, plus 8 questions the
corpus cannot answer. Embeddings `nomic-embed-text`, generation `qwen2.5:7b-instruct`, both
at temperature 0.

### Retrieval: chunking strategy against cutoff

```
  chunker     chunks   k  recall@k   hit@k   MRR@k  prec@k
  --------------------------------------------------------
  fixed           25   1     0.925   0.950   0.950   0.950
                       2     0.950   0.950   0.950   0.500
                       4     1.000   1.000   0.967   0.263
                       8     1.000   1.000   0.967   0.131
  recursive       30   1     0.925   0.950   0.950   0.950
                       2     1.000   1.000   0.975   0.525
                       4     1.000   1.000   0.975   0.263
                       8     1.000   1.000   0.975   0.131
```

**Heading-aware chunking reaches perfect recall at k=2, where fixed windows need k=4.** Same
corpus, same embedding model, same questions — half the context tokens for the same recall,
and a better MRR at every cutoff. That difference is worth more than most model upgrades,
and it is invisible without a harness.

Watch `prec@k` collapse as `k` grows: at k=8 it is 0.131, meaning seven of eight retrieved
chunks are distractors. Raising `k` until recall looks good is not free — it fills the
context with near-misses, which is precisely the condition under which a model invents.

### The score floor: can similarity alone tell answerable from unanswerable?

```
  in-corpus      min 0.617  median 0.712  max 0.844
  out-of-corpus  min 0.369  median 0.548  max 0.627
  separable=False  gap=-0.011  best floor 0.567 (93% correct), configured 0.57
```

**No.** The two distributions overlap by 0.011. A vector search has no concept of "nothing
here matches" — ask a documentation corpus about the weather and it returns the four
least-unrelated chunks with a straight face. A similarity floor catches most of that, and
the numbers above say exactly how much: at the configured 0.57, **two of eight** unanswerable
questions still clear it.

So there are two independent guards, and the measurement is what proves the second is not
redundant:

1. **The floor**, which abstains before spending a generation call — it caught 6 of 8.
2. **The model**, which can see that passages clearing the floor still do not contain the
   answer — it caught the remaining 2.

The floor itself was *chosen* from this measurement rather than by taste: in-corpus scores
bottom out at 0.617, so 0.57 raises the bar as far as it can go without losing a single
answerable question. Moving it from 0.55 to 0.57 cut leakage from 4/8 to 2/8 for free.

### Answers

```
  in-corpus answered     20/20
  of those, grounded     20/20   (cited a document the qrels mark relevant)
  out-of-corpus refused   8/8
```

## What the harness caught

Every item below was found by running the evals, not by reading the code.

**1. A perfect-retrieval, failed-answer case — the one that proves the split is worth it.**
Question q19 (*"Do I need TLS certificates on the API containers themselves?"*) abstained.
Retrieval was flawless: the right document ranked first at 0.661, recall 1.0. The corpus
answers it by implication — *"supply your own [ingress] and terminate TLS there"* — and the
model would not take that one step. Without separate retrieval metrics this reads as a
retrieval failure and you spend a day tuning chunk sizes for nothing.

The fix was one generic prompt rule permitting a single inferential step. The risk was
obvious: loosening abstention should leak out-of-corpus questions, especially the two that
clear the floor. **Measured, it cost nothing** — 20/20 answered and 8/8 still refused. The
tradeoff I expected did not exist, and guessing either way would have been wrong.

**2. Chunk context is load-bearing.** Each chunk is embedded with its document and heading
prepended (`chunking.py:embed_text`). Without it, a chunk reading *"a single job accepts a
file up to 5 GB"* is near-indistinguishable from the streaming document's event-size limit —
which is why the corpus contains five deliberately confusable pairs and the eval set asks
about both halves of several.

**3. Qdrant storage is forward-only across minor versions.** Upgrading the image from
v1.12.4 to v1.20.0 against an existing volume panicked the container on boot:
`unknown variant 'on_disk', expected 'mmap'`. The index is derived data, so the fix was to
rebuild it — but the lesson went into the repo as a pinned client range (`>=1.15,<1.21`)
matching the pinned server image, so a fresh clone cannot drift into the mismatch that
caused it.

## Quickstart

Needs Docker and [Ollama](https://ollama.com/download) on the host.

```bash
ollama pull nomic-embed-text        # embeddings, 768-dim
ollama pull qwen2.5:7b-instruct     # generation

docker compose up -d --build
docker compose exec api python -m rag_eval.ingest --chunker recursive

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"How many times is a failed webhook retried?"}' | jq
```

```json
{
  "answer": {
    "verdict": "answered",
    "reply": "Four retries after the initial attempt, five attempts in total. [1]",
    "sources": [{ "doc_id": "webhooks", "chunk_id": "webhooks#r1", "score": 0.7535 }]
  },
  "retrieval": { "top_k": 4, "best_score": 0.7535, "passed_floor": true, "score_floor": 0.57 }
}
```

Ask it something the corpus does not cover:

```json
{
  "answer": {
    "verdict": "abstained",
    "reply": "Nothing in the corpus matches that closely enough to answer from (best similarity 0.50, floor 0.57).",
    "sources": []
  }
}
```

### Why the models run on the host, not in a container

Ollama inside the Docker VM gets no Metal GPU, which makes a 7B model roughly an order of
magnitude slower. The API container reaches the host through `host.docker.internal`, mapped
to `host-gateway` in `docker-compose.yml` so it also works on Colima and plain Linux rather
than only Docker Desktop.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | `ok` / `empty` / `degraded`, plus the active config and chunk count |
| `POST` | `/search` | retrieval only, no generation — the endpoint you debug with |
| `POST` | `/ask` | the full answer, with its sources and a `retrieval` block |

`/ask` returns the retrieval trace on **every** response — scores, what was considered,
whether it cleared the floor. A RAG system you cannot inspect is a RAG system you cannot
debug, and that block is the difference between "the model lied" and "the retriever missed".

## Running the evals

```bash
uv run python evals/run_evals.py              # current config, retrieval only (fast)
uv run python evals/run_evals.py --sweep      # every chunker across k=1,2,4,8
uv run python evals/run_evals.py --full       # also generate answers (slow, ~28 calls)
uv run python evals/run_evals.py --sweep --json evals/runs/today.json
```

The ground truth lives in two files you can read in a minute:

- **`evals/qrels.yaml`** — 20 questions mapped to the documents that actually answer them.
  Hand-written, because a set generated by the same model under evaluation measures
  agreement, not correctness. Several sit deliberately between a confusable pair.
- **`evals/out_of_corpus.yaml`** — 8 unanswerable questions in three kinds: `far` (off
  domain), `near` (plausible platform questions the docs never answer), and `number` (invites
  a specific figure that does not exist). They fail differently, so they are labelled
  separately; `near` is much harder than `far`, and the table above shows why.

### Unit tests

36 tests, no model and no containers required, so CI gates on them:

```bash
uv run pytest -q
```

They cover chunk-boundary behaviour, the heading prefix, metric arithmetic against
hand-checked rankings, the score floor including its exact boundary, document
deduplication, both abstain paths, and that the floor abstains **without** calling the
model — a cheap guard that silently stops being cheap is a bug.

## Layout

```
corpus/                  10 authored markdown docs, 5 confusable pairs
src/rag_eval/
  chunking.py            fixed vs recursive; heading-aware embed text
  embed.py               Ollama /api/embed, batched
  store.py               Qdrant; reset() because ingest is not incremental
  retrieve.py            search + the score floor
  answer.py              context assembly, generation, both abstain paths
  schema.py              answered-without-sources is unrepresentable
  ingest.py              corpus -> chunks -> vectors -> Qdrant
  main.py                FastAPI: /healthz /search /ask
evals/
  qrels.yaml             20 judgements
  out_of_corpus.yaml     8 unanswerable, labelled by failure kind
  metrics.py             recall@k, hit@k, MRR@k, precision@k, written out
  run_evals.py           sweep, floor analysis, answer stage
tests/                   36 tests, no model needed
Dockerfile               multi-stage, non-root, healthcheck
docker-compose.yml       qdrant + api, one command
```

## Limitations

The numbers above are real, and small. Stated plainly:

- **The floor was tuned on the same 28 cases it is reported on.** That is overfitting, and
  with a set this size a held-out split would be more credible than the 93% figure. The
  honest claim is "0.57 is right for this corpus", not "0.57 is right".
- **20 judgements is a small set.** Enough to separate two chunking strategies, not enough
  for a confidence interval.
- **The corpus is authored, not real.** Written for this repo so the ground truth is exact
  and nothing is reproduced from a copyrighted source — but real documentation is messier,
  and messiness is where retrieval degrades.
- **Dense retrieval only.** No BM25, no hybrid fusion, no reranker. A cross-encoder reranker
  is the obvious next step, and the harness is the thing that would prove whether it helps.
- **Metrics are document-level, not chunk-level.** Retrieving the right document from the
  wrong section counts as a hit here.
- **Quote fidelity is not verified.** Sources are returned with their text, but nothing
  checks that the model's reply only asserts what those passages say.
- **One embedding model, one chat model.** The findings are about this pair.

## License

MIT.
