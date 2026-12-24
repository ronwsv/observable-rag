# Evaluation

RAG is two systems in one, so it is measured in two places.

## Retrieval (always, no LLM required)

Each question in [`dataset.jsonl`](dataset.jsonl) is labeled with the source
document that contains its answer. The harness retrieves the top-k chunks and
computes:

- **hit_rate@k** — did a relevant chunk make it into the top-k?
- **mrr@k** — how highly ranked was the first relevant chunk?
- **precision@k** — what fraction of retrieved chunks were relevant?

Because this needs no LLM, it is cheap and hermetic, and it runs in CI on every
push (with a minimum hit-rate gate so a retrieval regression fails the build).

```bash
python evals/run_eval.py
# or pin the backend:
GAPRAG_EMBEDDING_PROVIDER=hash python evals/run_eval.py
```

Reports are written to `evals/reports/latest.{json,md}`.

## Generation (optional, needs a real LLM)

With `GAPRAG_EVAL_GENERATION=1` and a configured LLM (Ollama / OpenAI / Anthropic),
the harness also generates answers and uses an **LLM-as-judge** to score
**faithfulness** — whether every claim in the answer is supported by the retrieved
context. This is the direct measure of hallucination.

```bash
GAPRAG_EVAL_GENERATION=1 GAPRAG_LLM_PROVIDER=ollama python evals/run_eval.py
```

The generation step wraps the LLM in the project's `ResilientLLM`, so it rides through
transient `429`/`5xx` errors with backoff instead of letting one failed call abort the
whole run — which matters for a rate-limited hosted judge. Any **OpenAI-compatible**
endpoint works through the `openai` provider by pointing it at a base URL, e.g. Groq:

```bash
OPENAI_API_KEY=$GROQ_API_KEY OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
GAPRAG_EVAL_GENERATION=1 GAPRAG_LLM_PROVIDER=openai GAPRAG_LLM_MODEL=openai/gpt-oss-120b \
GAPRAG_EVAL_DATASET=adversarial.jsonl python evals/run_eval.py
```

> **Caveat:** faithfulness is only as trustworthy as the judge. Using the *same* model to
> generate and to judge is self-grading and distorts the score — prefer a judge model
> different from the generator, and read the number as directional on a 17-question set.

## Adversarial set

[`dataset.jsonl`](dataset.jsonl) is authored alongside the corpus, so its questions
share vocabulary with it and even the lexical baseline scores highly.
[`adversarial.jsonl`](adversarial.jsonl) asks the *same facts* in paraphrased,
jargon-free, scenario-style language ("the randomness dial" for temperature, "the
fetched shortlist" for top-k), so keyword overlap with the source is low on purpose.

Point the harness at it with `GAPRAG_EVAL_DATASET` (reports are written under the
dataset's own stem, e.g. `reports/adversarial.{json,md}`, so the main `latest` report
is not clobbered):

```bash
GAPRAG_EMBEDDING_PROVIDER=hash                  GAPRAG_HYBRID_SEARCH=0 GAPRAG_EVAL_DATASET=adversarial.jsonl python evals/run_eval.py
GAPRAG_EMBEDDING_PROVIDER=sentence_transformers GAPRAG_HYBRID_SEARCH=0 GAPRAG_EVAL_DATASET=adversarial.jsonl python evals/run_eval.py
```

Latest run (`k=4`, 17 paraphrased questions):

| Config | hit_rate@4 | MRR@4 | precision@4 |
|---|---|---|---|
| `hash` (lexical), dense only — easy set | 1.000 | 0.956 | 0.500 |
| `hash` (lexical), dense only — **adversarial** | 0.941 | 0.750 | 0.382 |
| `sentence_transformers`, dense only — **adversarial** | 0.882 | 0.755 | 0.485 |
| `hash` + hybrid (BM25, RRF) — **adversarial** | 1.000 | 0.926 | 0.441 |
| `sentence_transformers` + hybrid — **adversarial** | 1.000 | 0.902 | 0.456 |

**What this teaches** (and it is not the tidy "semantic wins" story): paraphrasing
degrades *both* backends — MRR drops from ~0.96 to ~0.75 dense-only — and on a tiny,
jargon-dense corpus a *small* semantic model does **not** reliably beat the lexical
baseline on hit rate (it trades a little recall for better precision). What actually
recovers recall is **fusing dense + lexical signals** (hybrid search, BM25 + RRF),
which pushes hit_rate back to 1.000 for both. The honest lesson: measure on hard,
out-of-vocabulary questions, and reach for hybrid before reaching for a bigger model.

## Extending the set

Add rows to `dataset.jsonl` (or `adversarial.jsonl`). Keep them in version control so
results are comparable over time, and re-run on every change to chunking, the
embedding model, top-k, or the prompt — treat a drop in hit rate or faithfulness as a
regression.
