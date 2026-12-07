# overlap-distribution

Figures and the dataset table built on the lexical overlap between a query and the
title of its target concept. The overlap is counted in padded character 3-grams and
IDF-weighted (below), not with the Ngo word overlap in `stats.json`.

| Output | Thesis | Script |
|---|---|---|
| `datasets-table.tex` | body rows of `tab:datasets` (Ch. 5 `sec:corpus-stats`; German, English and cross-lingual datasets in one table), pasted into `chapters/05-methodology.tex` by hand. Numbers exactly as in `stats.json`; only the total row is summed. | `plot.py` |
| `overlap-histograms.pdf` | `fig:overlap-distribution` (Ch. 5): the overlap in bins of 0.05, one histogram per measured split (20 splits) | `plot.py` |
| `word-vs-3gram.pdf` | `fig:word-vs-3gram` (Ch. 5): the IDF-weighted overlap over whole words vs. padded 3-grams, four German splits | `plot.py` |
| `hits-by-overlap.pdf` | `fig:hits-by-overlap` (Ch. 6 `sec:lexical-overlap`): Hits@10 per overlap bin and retriever, four main splits | `plot_hits.py` |
| `hits-by-overlap-all.pdf` | `fig:hits-by-overlap-all` (Ch. 6): the same for all 20 splits | `plot_hits.py` |

`plot.py` still contains `plot()`, which draws the 4-bucket bar figures
`overlap-distribution.pdf` / `overlap-distribution-en.pdf`; it is not called and the
thesis does not use those files.

## Data

`data/` holds each dataset's `stats.json`, `dataset-metadata.json` and
`lexical-overlap.json`, copied verbatim from
`code/benchmark/datasets/`
on the dev machine. `dataset-metadata.json` and `lexical-overlap.json` come from build
`2026.11.04-fb2b29a1`, the sixteen datasets the reported run
`idbbaef96-b39b15768-sc23592c6-r6301c102` measured; `stats.json` is the copy of
build `2026.10.25-53e9e7d0` (release 0.2.9), whose counts are the same. The datasets
are the seven German ones and nine English and cross-lingual ones (`<x>-en`,
`<x>-de2en`, `<x>-en2de` for snomed, loinc, orpha). `icd10who-de` is the
`2026.08.31-12752a1e` build: built, not measured (its ClaML corpus of 15,855 concepts
does not match the 12,593 ICD-10-WHO documents of the deployed index), so it is in
the table, marked, and not in the figures.

Two numbers are not in `stats.json` and are set in `plot.py` (`SOURCE_TOTALS`):
the full-release totals of SNOMED CT (379,991 concepts) and LOINC (109,325
codes), of which the corpora are the German slice. For every other row, "in
release" is `terminology_version_evidence.concepts_in_release`.

Two more data files are made on the dev machine, where the per-query files are:

- `data/overlap-fine.json` (`fine.py`): per dataset and split, the queries at exactly
  0, at exactly 1 and in 20 bins of 0.05, on `bm25_3gram_wb_w` and `bm25_word_w`,
  from the benchmark's per-query overlap sidecars, with their sha256.
- `data/hits-by-overlap.json` (`hits.py`): Hits@10 per bin and retriever, joining the
  reported run's `per-query.jsonl` with the same sidecars. `plot_hits.py` refuses to
  draw unless both files rest on the same sidecars.

How to run them is in each script's docstring.

## The overlap axis

`data/<name>.lexical-overlap.json` is the provenance file the retrieval-benchmark
wrote next to each dataset (`lexical_overlap.py`). The figures draw its
`bm25_3gram_wb_w` axis:

    overlap_w(q) = max over the relevant titles t of
                   sum idf(g) over A(q) ∩ A(t)  /  sum idf(g) over A(q)

with A the padded character 3-grams of the index field `text_gram3_wb` after
core-lib's `LexicalChainAnalyzer(GRAM3_WB)` -- the field the `bm25_3gram_wb`
retriever searches -- and idf BM25's, `ln(1 + (N - df + 0.5) / (df + 0.5))`,
counted over the dataset's own titles. It runs through core-lib's `AnalyzeCli`
compiled against core-lib ace26cc (lucene-index 4e88c742, release v0.2.10). The
reported index dbbaef96 is built with core-lib a7f3b7ec, whose overlap files are
byte-identical to these for all 16 datasets (checked 2026-11-21). They are identical, histogram for
histogram, to those of core-lib 72bcd8bd (0.2.9) and d95489ad (0.2.8), which have
the same analyzer code. `plot.py` refuses to draw a dataset whose file was made for
another dataset build (`content_sha256`) or another core-lib commit.

Why this axis: of the four the benchmark records -- words or padded 3-grams, each
plain or IDF-weighted -- the 3-gram ones predict best whether the 3-gram retriever,
the stronger lexical baseline, finds the answer (continuous AUC of the overlap for
hit@10). Measured on 600 queries per dataset split through the deployed
search-service (2026-09-27): 0.919 weighted, 0.907 unweighted and 0.859 / 0.846 for
words. On the v0.2.10 run (all 20 splits pooled, 87,551 queries; its BM25 rows equal the
reported run's within 0.0004): 0.900
weighted, 0.903 unweighted and 0.794 / 0.790 for words: the 3-grams win clearly, the
weighting does not (it is kept because it is how BM25 scores a term). A word overlap
of 0 is not "unreachable": the 3-gram retriever still finds 27% of those queries,
and 6% at a 3-gram overlap of 0. The 0 and 1 buckets are the same weighted or not;
weighting only moves queries that share nothing but common 3-grams ("en_") towards
the lower buckets.

Regenerate the files on the dev machine with
`retrieval-benchmark lexical-overlap --core-lib ace26cc --dataset datasets/<name>`
and copy `datasets/<name>/lexical-overlap/<commit>.json` here.

## Colors

The histograms use one blue from `thesis_style`: the inner 0.05 bins in `BLUE_DARK`,
the single values at exactly 0 and exactly 1 in `BLUE_LIGHT`, drawn apart from the
inner bins. The hits figures use the retriever look of `src/retrievers`.

## Regenerate

```bash
cd generate
direnv exec <thesis repo> uv run python overlap-distribution/plot.py        # table + Ch. 5 figures
direnv exec <thesis repo> uv run python overlap-distribution/plot_hits.py   # Ch. 6 figures
```

Run inside the thesis dev shell (direnv) so `kpsewhich` finds TeX Gyre Pagella, the
thesis font; without it matplotlib falls back to its default font. Then copy the
PDFs into `thesis/thesis/assets/figures/` by hand (repo
convention). When the datasets are rebuilt, re-copy `data/` from the build the
published run measured, and re-run.
