# Shared ICD-10-GM + SNOMED CT search with the console's pipelines (fig:shared-search)

One-off measurement for the thesis, Ch. 6 "One Model across Coding Systems" (RQ3), made
2026-11-21 on the local dev stack (`dev/dev-stack.sh up --env stage`, GTX 1080 Ti) at the pins of
the reported run `idbbaef96-b39b15768-sc23592c6-r6301c102`. Nothing pushed, released or started
in CI/SLURM; the stack was stopped afterwards.

Why: the reported run publishes its own shared search (retrieval-benchmark
`scripts/shared-search.py`, `shared-search.jsonl` in the run's package), but only with the
bare dense fields. The thesis reports e5 and Arctic as the console runs them (e5 on the label
field with its instruction, Arctic on the bare field with `query: `), so this is the same
script (`shared-search-templated.py`, benchmark 39b15768) with the two console pipelines added
to `RETRIEVERS`. Nothing else changed: the sweep's 5,000 sampled queries, limit 100,
leave-one-out, filtered side = the run's own rows and ranks.

Sanity: the five rows the run also published (BM25 words, BM25 3-grams and the three bare
fields) equal the run's `shared-search.jsonl` to every printed digit (run.log).

| file | what |
|---|---|
| `shared-search.jsonl` | one row per (split, retriever): filtered and shared nDCG@10, Recall@100, Hits@10, share of the filtered top-10 hits lost |
| `shared-search-templated.py` | the script as run (copy of benchmark 39b15768 `scripts/shared-search.py` + two retrievers) |
| `run.log` | its output |
| dev machine `~/measurements/2026-11-21/shared-templated/results/shared-search-per-query.jsonl` | the shared ranks per query (not copied) |

Rerun, from the retrieval-benchmark checkout on the dev machine with the stack up:

    uv run --frozen python ~/measurements/2026-11-21/shared-templated/shared-search-templated.py \
        --datasets-dir ~/dev-stack/datasets/2026.11.04-fb2b29a1 \
        --results ~/dev-stack/bench/published-idbbaef96-b39b15768-sc23592c6-r6301c102/results.jsonl \
        --out ~/measurements/2026-11-21/shared-templated/results/shared-search.jsonl \
        --index-url http://127.0.0.1:8080

`2026-11-18-bare/` holds the earlier one-off measurement (bare fields only, local stack, with
bootstrap CIs); it is no longer drawn.
