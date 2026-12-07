# Open: make the embedding cache reusable without slowing the sweep down

Self-contained problem statement. Everything below is measured; the numbers are
reproducible with the commands given.

## The situation

`evaluate_dense` scores queries against the corpus in chunks. The chunk size is
derived from **free VRAM at call time**:

```python
budget_bytes = int(torch.cuda.mem_get_info()[0] * 0.25)
corpus_chunk_size = max(1000, min(50_000, budget_bytes // 4 // len(queries)))
```

Two consumers of that number pull in opposite directions.

**Speed wants few chunks.** The chunk count drives beir's per-chunk Python top-k
merge, which dominates wall time at scale. Measured on snomed-de (118,790
documents x 77,278 queries) on an RTX 6000 Ada:

| chunks | wall |
|---|---|
| 18 | 770 s |
| 5 | 331 s |
| 3 | 229 s |

All three score identically (nDCG@10 0.8713).

**The cache wants a stable chunk layout.** `--cache-dir` keys each entry on the
sha256 of the exact text list handed to `encode_corpus`. That list *is* a chunk.
So if free VRAM differs between two runs, the chunk boundaries move, the keys
change, and every entry misses.

## What was already tried, and why it was reverted

Pinning the budget to the fixed 2 GB fallback whenever `cache_dir` is set. It
made the layout deterministic and the cache reliable — and it gave **18 chunks on
snomed-de where the adaptive value gives 4**. `snomed-de/synonym` with
e5-small went from **220 s to 1414 s**, a 6.4x regression, on the single
slowest dataset in the sweep. Reverted; see the NOTE in `eval/runner.py` above
`encoder = PrefixedSentenceBERT(...)`.

Deriving the budget from **total** VRAM instead of free was considered and
rejected on the same grounds it would fail in practice: the GPUs are shared. A
card that already holds someone else's job has no more room than free VRAM says,
and sizing to total would OOM. The SLURM GPUs are GTX 1080 Ti with **11 GB**, so
the margin is thin there in a way it is not on the 48 GB dev card.

The current state is adaptive chunking (fast, correct, cache sometimes misses)
plus a README note telling people to start on an idle GPU.

## RESOLVED (2026-08-31): direction 3, measured

`--encode-block-size N` on `scripts/sweep.py`. `encode_corpus` re-blocks into
fixed blocks of N regardless of the chunk beir hands it, so the cache key stops
depending on free VRAM while the scoring loop keeps its adaptive chunk size.
The two budgets are now separate numbers, which is what direction 3 below
proposed.

The open question was whether the re-grouping moves a metric —
sentence-transformers length-sorts within each call, so the vectors do change
in their last bits. Measured on icf-de/synonym with e5-small, cache OFF so
only the encoding path differs:

| metric | unblocked | blocked (2048) | delta |
|---|---|---|---|
| nDCG@10 | 0.2848 | 0.2848 | 0 |
| nDCG@100 | 0.356 | 0.356 | 0 |
| Recall@10 | 0.5374 | 0.5374 | 0 |
| Recall@100 | 0.8645 | 0.8645 | 0 |
| MRR@10 | 0.2066 | 0.2066 | 0 |
| MAP@10 | 0.2069 | 0.2069 | 0 |

Identical to four decimal places on every metric — consistent with the earlier
finding that 18, 5 and 3 chunks all score nDCG@10 0.8713 on snomed-de. Wall
time 21.3 s against 18.5 s on this row, which is noise at this size; the win
this is for is the 770 s / 229 s spread on snomed-de, and cache reuse across
machines with different cards.

It stays OPT-IN. The measurement above is one dataset and one model, and the
number that matters — snomed-de at scale — has not been re-measured since. Turn
it on deliberately, per the checks below, rather than inheriting it.

## What a good fix looks like

Make cache reuse independent of the chunk layout **without** fixing the layout.
The cache must keep its present property: it never changes a number. That is
tested — `tests/test_embedding_cache.py::test_cached_encoding_equals_uncached`
and `::test_cached_tensor_lands_on_the_same_device_as_an_uncached_one`.

Directions worth exploring, roughly in order of promise:

1. **Cache at whole-corpus granularity, serve chunks from it.** Encode the full
   corpus once in `evaluate_dense`, cache that single array, and hand beir a
   wrapper whose `encode_corpus` slices the precomputed array instead of
   encoding. Chunking then only affects scoring, never encoding, and the cache
   key becomes the corpus itself.
   *The catch:* encoding the whole corpus in one call batches differently from
   encoding it in chunks (sentence-transformers length-sorts within each call),
   so the vectors would move in their last bits relative to today's uncached
   path. That is a one-time step change, not a per-run instability — but it has
   to be measured and stated, not assumed. Compare with the harness in
   `/tmp` history or re-write it: old code vs new, same texts, exact top-10.

2. **Key on content, not on the call.** Cache per text (or per fixed-size block
   of the corpus in a canonical order, e.g. blocks of 4096 in corpus order),
   independent of how beir happens to chunk. Assembly then costs a gather.
   *The catch:* same batching caveat as (1), plus per-entry overhead.

3. **Decouple the two budgets.** The score-matrix budget (speed) and the
   encoding batch layout (cache key) do not have to be the same number. If
   `encode_corpus` were always called with a canonical block size while the
   *scoring* loop kept using the VRAM-derived chunk size, both consumers get what
   they want. This is likely the smallest change that fully solves it — it needs
   a look at whether beir's `DenseRetrievalExactSearch` can be given the two
   separately, or whether it needs a thin subclass.

## How to check any fix

```sh
# 1. the cache must still not change a number
uv run pytest tests/test_embedding_cache.py -q

# 2. cache off vs on, same code, must agree on every metric
#    (icd10gm-de/lookup is a good row: query-heavy, one chunk either way)

# 3. the regression this is about -- must stay near 220 s, not 1414 s
uv run python scripts/sweep.py --datasets-dir datasets --datasets snomed-de \
    --models intfloat/multilingual-e5-small --no-bm25 --out /tmp/check.jsonl

# 4. a second run of (3) must be much faster and score identically
```

## Context worth knowing before comparing against recorded results

`sweep/results.jsonl` is **not** a reproducible reference for dense rows. 77 of
its rows have no `provenance`, so their device count and batch size are unknown,
and `eval/model.py` documents multi-device encoding as worth 4e-4 on MRR@10.
Checked directly: the code as of 2744f7e — before any of the recent performance
work — reproduces the *current* numbers exactly and disagrees with the recorded
file by up to 4.6e-3 on `icf-de/synonym` with e5-large-instruct. The file is
stale, not the code.

The test that does work is the same code with the feature on and off.
