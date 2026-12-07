# Shared ICD-10-GM + SNOMED CT search: does BioLORD prefer SNOMED CT?

One-off measurement for the thesis, Ch. 6 "One Model across Coding Systems" (RQ3), made
2026-11-18 on the local dev stack. No benchmark code changed, nothing pushed, released or
started in CI/SLURM.

**Answer: no SNOMED preference.** In the shared search every model loses a lot on ICD-10-GM
(SNOMED CT has 6.9x the German documents, and many of its concepts are correct answers the
qrels do not know). BioLORD's absolute nDCG@10 drop is the largest only because it starts
highest. Relative to its starting level it loses as much as Arctic (difference +1.2 %
[-0.2, +2.6], CI includes 0) and less than e5. Of the codes it had in the filtered top 10, it
loses the fewest (32.9 %, vs 37.6-45.4 % for the controls; every difference's CI excludes 0).
The reverse direction (ICD-10-GM in SNOMED CT results) costs every model ~2-3 % of nDCG@10.

**Caveat.** A SNOMED CT concept can be a correct answer for an ICD-10-GM query; the qrels
cannot know that. The shared numbers are a lower bound, and an intrusion is "a slot used by
the other system", not an error. The model comparison answers the bias question because the
equivalents are the same for every model.

## Files

| file | what |
|---|---|
| `measure.py` | the measurement: both modes, per-query results, summary.json |
| `conditional.py` | the level-independent comparison (relative drop, drop-out share), conditional.json |
| `report.py` | results.md, examples.md, shared-vs-filtered.png (run conditional.py after it) |
| `per-query.jsonl` | one row per (split, query, retriever, mode): rank of the first relevant code, nDCG@10, Recall@10/100, Hits@10, the systems of the top 10, the top 10 (code, system, display) |
| `summary.json` | all aggregates: per split and retriever filtered/shared/delta [CI], intrusion, rank shift, BioLORD minus control, sanity check, corpus sizes |
| `conditional.json` | relative nDCG@10 drop and drop-out share, per retriever and BioLORD minus control, with CIs |
| `results.md` | the tables |
| `examples.md` | 8 ICD-10-GM queries where SNOMED CT pushed BioLORD's code (rank 1-3) out of the top 10 |
| `shared-vs-filtered.png` | Hits@10 and nDCG@10, filtered (hollow) and shared (filled), both splits, every retriever |
| `run.log` | the measurement's output |

Rerun (stack up with `dev/dev-stack.sh up --env stage`), from the retrieval-benchmark checkout:

    uv run --frozen python ~/measurements/2026-11-18/shared-icd-snomed/measure.py
    uv run --frozen python ~/measurements/2026-11-18/shared-icd-snomed/report.py
    uv run --frozen python ~/measurements/2026-11-18/shared-icd-snomed/conditional.py

## Pins (local dev stack, stage's values)

| | |
|---|---|
| index | `dbbaef96` (core-lib `a7f3b7ec`, builder `89f8bd36`, built 2026-11-10T15:50:32Z) |
| search-service | `c23592c6` (local checkout, clean) |
| rerank-service | `6301c102` (local checkout, clean; embedders BioLORD-2023-M, Arctic Embed L v2.0, e5-large-instruct @1.0.1) |
| core-lib | `a7f3b7ec` |
| retrieval-benchmark | `bb850401` (sampling `runner._load_beir`, unchanged) |
| datasets | `2026.11.04-fb2b29a1` |
| GPU | NVIDIA RTX 6000 Ada (48 GB) |

## Design

- **filtered**: `systems` = the dataset's own system, as the benchmark sends it.
- **shared**: `systems` = [ICD-10-GM, SNOMED CT] for every query. search-service ORs the
  entries (`ConceptQueryBuilder.buildSystemFilterQuery`: one SHOULD clause per system URL), so this
  searches exactly the two systems' documents. ICD-10-WHO is left out on purpose (its twins of
  ICD-10-GM codes would hide the effect).
- Splits `icd10gm-de/lookup`, `snomed-de/synonym`; the benchmark's 5,000 seeded queries per split.
- Request as the benchmark's: `limit` 100, German (not sent), `vector_mode` named, leave-one-out
  as `runner.own_codes` builds it (a no-op since the index holds titles only).
- Retrievers `bm25_word`, `bm25_3gram_wb`, `e5_large_bare_exact`, `arctic_bare_exact`,
  `biolord_bare_exact`. Relevance: the own-system qrels, unchanged. Metrics per query by
  pytrec_eval, as BEIR computes them.
- 95 % paired bootstrap CIs: 1,000 resamples of the query ids, seed 0, the same resamples
  for every retriever, so a difference of deltas is paired too.
- German documents in the shared search: ICD-10-GM 17,177, SNOMED CT 118,790 (6.9x).

## Sanity check

The filtered mode reproduces this morning's local run (`../local/results/`) exactly: the same
5,000 query ids per split, **0 rank differences** in all 10 (split, retriever) rows, nDCG@10
and Recall@100 equal to the 4th decimal (one row differs by 0.0001 in rounding).

## Results

### ICD-10-GM de, lookup (SNOMED CT intruding)

| retriever | nDCG@10 filtered -> shared | delta [CI] | relative | Recall@100 delta [CI] | SNOMED share of top 10 | filtered top-10 hits lost |
|---|---|---|---|---|---|---|
| BM25 words | .160 -> .094 | -.066 [-.071, -.061] | -41.4 % | -.084 [-.092, -.077] | 64.6 % | 41.2 % |
| BM25 3-grams | .272 -> .153 | -.119 [-.125, -.112] | -43.6 % | -.164 [-.175, -.154] | 76.0 % | 37.6 % |
| e5-large-instruct | .318 -> .150 | -.168 [-.174, -.161] | -52.8 % | -.211 [-.223, -.201] | 83.3 % | 45.4 % |
| Arctic Embed L v2.0 | .335 -> .173 | -.162 [-.168, -.155] | -48.4 % | -.195 [-.205, -.184] | 81.0 % | 39.5 % |
| BioLORD-2023-M | .534 -> .282 | -.252 [-.259, -.245] | -47.2 % | -.134 [-.143, -.125] | 76.4 % | 32.9 % |

BioLORD minus control [95 % CI]:

| control | nDCG@10 delta | relative nDCG@10 change | Recall@100 delta | top-10 hits lost |
|---|---|---|---|---|
| Arctic | -.090 [-.098, -.082] | +1.2 % [-0.2, +2.6] | +.061 [+.047, +.075] | -6.6 % [-8.8, -4.4] |
| e5 | -.084 [-.092, -.075] | +5.6 % [+4.2, +7.2] | +.078 [+.064, +.092] | -12.5 % [-14.6, -10.3] |
| BM25 3-grams | -.133 [-.141, -.125] | -3.5 % [-5.5, -1.7] | +.031 [+.017, +.044] | -4.7 % [-7.0, -2.3] |

Read: the absolute nDCG@10 delta is larger for BioLORD because it has more to lose; relative
to its level it is the same as Arctic, better than e5, slightly worse than BM25 3-grams.
Recall@100 and the share of top-10 hits lost both favour BioLORD: when it has the right code,
SNOMED CT takes it away less often than for any control.

### SNOMED CT de, synonym (ICD-10-GM intruding)

| retriever | nDCG@10 filtered -> shared | delta [CI] | relative | ICD share of top 10 | filtered top-10 hits lost |
|---|---|---|---|---|---|
| BM25 words | .409 -> .397 | -.012 [-.013, -.010] | -2.9 % | 7.1 % | 1.5 % |
| BM25 3-grams | .564 -> .545 | -.018 [-.021, -.016] | -3.3 % | 12.0 % | 2.3 % |
| e5-large-instruct | .689 -> .675 | -.015 [-.017, -.013] | -2.1 % | 8.3 % | 0.7 % |
| Arctic Embed L v2.0 | .709 -> .693 | -.017 [-.019, -.015] | -2.4 % | 9.6 % | 0.9 % |
| BioLORD-2023-M | .875 -> .855 | -.020 [-.022, -.018] | -2.3 % | 13.7 % | 0.4 % |

Small for every model, as expected from the small ICD-10-GM corpus. All tables with
Recall@10, Hits@10, rank shift and the sanity rows: `results.md`.

### Examples (icd10gm-de/lookup, BioLORD; `examples.md` has 8 with the full top 10)

445 queries had the correct code at rank 1-3 filtered and below rank 10 shared. What took
the places is mostly SNOMED CT's more specific concept for the same thing:

- "Abnormes Vektorkardiogramm [VKG]", gold R94.3 *Abnorme Ergebnisse von kardiovaskulären
  Funktionsprüfungen* (1 -> 21): SNOMED 442774008 *Vektorkardiogramm abnorm* at rank 1, an
  exact equivalent, then other abnormal cardiac tests.
- "Adenokarzinom des Collum uteri", gold C53.9 *Bösartige Neubildung: Cervix uteri, n. n. bez.*
  (3 -> 21): SNOMED 254887002 *Adenokarzinom der Cervix uteri* at rank 1, an exact equivalent.
- "Abszess des Vas deferens", gold N49.1 *Entzündliche Krankheiten des Funiculus spermaticus, ...
  des Ductus deferens* (2 -> 16): SNOMED *Samenstrangabszess*, *Phlegmone des Vas deferens*,
  *Entzündung des Vas deferens*: close, more specific neighbours.
- "Abhängigkeit von Dextromethorphan", gold F11.2 *... durch Opioide: Abhängigkeitssyndrom*
  (1 -> 13): SNOMED *Opioid-Abhängigkeit* (an equivalent of the gold's class) among other
  substance dependencies and Dextromethorphan concepts.
- "Abusus von Nasentropfen", gold F55.8 (3 -> 26): SNOMED *Rhinitis medicamentosa*, the clinical
  picture, beside unrelated nose and drug concepts; ICD-10-GM F55 (the parent) is still at 6.
