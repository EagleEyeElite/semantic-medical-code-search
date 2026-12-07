# retrieval-benchmark

Retrieval-quality benchmark for embedding models over **German medical terminology**
(BEIR-format eval). Empirical core of the master's thesis *Semantic Search for German Medical
Terminology* (Fraunhofer FOKUS + gematik).

It turns the intrinsic structure of official German terminologies (code → preferred
term = corpus; synonyms / thesaurus phrases = queries) into a BEIR dataset, then
scores BM25 + dense embedding models with standard IR metrics — no manual annotation.

## Architecture

Sources produce one shared `Concept` model; the builder is source-agnostic; eval is
dataset-agnostic.

```
src/retrieval_benchmark/
  concept.py          # shared model: Concept(code, preferred, synonyms, kind, parent) + helpers
  tfc_bridge.py       # low-level JPype bridge to the Java tfc ClaML converter
  sources/
    claml.py          # ClaML (ICD-10-GM/WHO, OPS, ICD-O-3, ICF) via the tfc fat jar (in-process)
    orphanet.py       # Orphanet ORPHAcodes (rare diseases) via the same tfc fat jar
    snomed.py         # SNOMED CT German edition -> snomed.build(out) builds the dataset
    alphaid.py        # BfArM Alpha-ID / alphabet index -> `lookup` (code, phrase) query pairs
    termzilla.py      # SNOMED CT + LOINC via the live termzilla FHIR $expand
  beir/builder.py     # Concepts (+ index pairs) -> BEIR dataset (corpus/queries/qrels/stats)
  eval/               # PrefixedSentenceBERT + evaluate_dense / evaluate_bm25 + overlap stratification
  cli.py              # `retrieval-benchmark build … | eval …`
```

Design: **ClaML and Orphanet in-process via tfc** (post-coordination expanded correctly),
**SNOMED + LOINC via the live termzilla `$expand`** (no RF2 parsing), **Alpha-ID in
Python** (nothing off-the-shelf handles it).

## Setup

```sh
uv sync                       # Python 3.12 + deps (torch, jpype, beir, …)
                              # tfc converter fat jar: vendor/tfc/tfc-1.3.0.jar
```

Source data (BfArM ClaML + Alpha-ID) is **licensed** — see
[`docs/downloads.md`](docs/downloads.md), then `bash scripts/extract_sources.sh` to
unpack `downloaded/*.zip` into `data/`. SNOMED/LOINC need no local data (read from the
terminology server, configured with `TERMZILLA_URL`).

## Build datasets

```sh
# ClaML terminology, both query splits (in-process tfc; post-coordination expanded):
retrieval-benchmark build claml --terminology icd10gm \
    --claml   data/icd10gm2026syst-claml/Klassifikationsdateien/icd10gm2026syst_claml_*.xml \
    --alphaid data/alphaidse2026/icd10gm2026_alphaidse_edvtxt_*.txt \
    --out datasets/icd10gm-de

# Orphanet rare diseases, both query splits (in-process tfc; retired codes dropped):
retrieval-benchmark build orpha \
    --nomenclature data/orphanet/ORPHAnomenclature_de.xml \
    --alphaid      data/alphaidse2026/icd10gm2026_alphaidse_edvtxt_*.txt \
    --out datasets/orpha-de

# SNOMED CT, whole German edition from the live termzilla server (~5 min,
# `synonym` split only). `--isa <sctid>` narrows it to one hierarchy:
retrieval-benchmark build snomed --out datasets/snomed-de

# SNOMED CT in English (all 379,989 concepts with an en-US display; synonyms
# as queries, no FSNs) and across languages (German terms against the English
# displays, English terms against the German ones) -- 2026-10-25:
retrieval-benchmark build snomed --language en-US --out datasets/snomed-en
retrieval-benchmark build snomed-cross --queries de-DE --corpus en-US --out datasets/snomed-de2en
retrieval-benchmark build snomed-cross --queries en-US --corpus de-DE --out datasets/snomed-en2de

# LOINC, German linguistic variant, release-pinned (~3 min, `synonym` split only):
retrieval-benchmark build loinc --out datasets/loinc-de

# LOINC and ORPHAcodes in English and across languages (2026-10-25), as SNOMED's:
retrieval-benchmark build loinc --language en-US --out datasets/loinc-en
retrieval-benchmark build loinc-cross --queries de-DE --corpus en-US --out datasets/loinc-de2en
retrieval-benchmark build loinc-cross --queries en-US --corpus de-DE --out datasets/loinc-en2de
retrieval-benchmark build orpha --nomenclature data/orphanet/ORPHAnomenclature_en_2025.xml \
    --out datasets/orpha-en
retrieval-benchmark build orpha-cross \
    --queries-nomenclature data/orphanet/ORPHAnomenclature_de.xml \
    --corpus-nomenclature  data/orphanet/ORPHAnomenclature_en_2025.xml \
    --alphaid data/alphaidse2026/icd10gm2026_alphaidse_edvtxt_*.txt --out datasets/orpha-de2en
retrieval-benchmark build orpha-cross \
    --queries-nomenclature data/orphanet/ORPHAnomenclature_en_2025.xml \
    --corpus-nomenclature  data/orphanet/ORPHAnomenclature_de.xml --out datasets/orpha-en2de
```

Other ClaML terminologies: `--terminology icd10who|ops|icdo3|icf` (ICF uses its
`*digit` corpus kinds automatically). Add `--context 2` for OPS and ICF, whose leaf
labels are context-free fragments (`Periorbital`, `2 Segmente`, `Mit primärem
Wundverschluss`): it writes the nearest ancestor labels into each document's `text`,
without which no embedding model can represent the document at all. Each dataset folder is standard BEIR:
`corpus.jsonl`, `queries.jsonl`, `qrels/{lookup,synonym,test}.tsv`, `stats.json`.

**SNOMED** is a one-call rebuild, in Python as well as on the CLI — nothing is cached
and no source file is licensed into the repo, so re-run it whenever the server picks
up a new release:

```python
from retrieval_benchmark.sources import snomed
snomed.build("datasets/snomed-de")            # whole tree, ~5 min -> BEIR folder
snomed.build("datasets/snomed-disorders", root="64572001")   # or one hierarchy
```

It keeps only the 118,790 of 379,991 concepts that carry a German term (the rest have
English labels only — `--keep-untranslated` to include them anyway) and records each
concept's SNOMED semantic tag as its `kind`, so the corpus can be sliced by hierarchy
afterwards without re-expanding.

**English, and across languages.** Through the service, each dataset searches
the designations of its corpus language (`datasets.DATASET_LANGUAGES`, sent as
search-service `languages`; German sends nothing, so a German request is the one
from before languages). The English one leaves each query's own designation out
like the German one; the cross-lingual two leave nothing out (a German query is
no English designation). A query spelled exactly like its target's title is
dropped as trivial, as everywhere: 15,006 German terms are their English
display verbatim. SNOMED CT shares one
concept id across its language editions -- the qrels need no mapping, and
neither do LOINC's codes or the ORPHAcodes. Their
figures are drawn apart from the German ones: `plots.py --datasets snomed-en
snomed-de2en snomed-en2de loinc-en loinc-de2en loinc-en2de orpha-en orpha-de2en
orpha-en2de --suffix=-en`.

LOINC in English is every active code of 2.82 (97,314) asked with its English
fully specified name, colon notation broken into words as in German; the
English *ShortName* is no query, as German has none. Across languages a query
is the other language's long common name and FSN. ORPHAcodes in English are the
9,784 active codes of the 2025 English pack (`docs/downloads.md`), asked with
their English synonyms -- no `lookup` split, Alpha-ID-SE being German, except in
`orpha-de2en`, where its 19,198 German phrases ask against the English names.

**LOINC** is the same one-call rebuild as SNOMED, and pinned to a release:

```python
from retrieval_benchmark.sources import loinc
loinc.build("datasets/loinc-de")               # LOINC 2.82, de-DE -> BEIR folder
```

The German linguistic variant is a set of designations over the ordinary LOINC
concepts, not a value set of its own, so the German slice is cut by
`displayLanguage` rather than by picking a different value set: of release 2.82's
109,325 codes, 18,712 carry a German `LONG_COMMON_NAME` and 18,010 of those are
active. That is deliberately the same rule `lucene-index-builder` applies, so the
corpus is document-for-document the `http://loinc.org|2.82` slice of the deployed
index — a benchmark whose corpus is not the indexed corpus grades the deployed
system for documents it was never given. `--version` pins the release (the server
carries 2.76–2.82 and picks one otherwise, moving the corpus under a fixed qrels
file); `--keep-untranslated` and `--keep-inactive` widen the scope back out.

> **Read the split before reading its numbers.** LOINC's only intrinsic German
> query material is the *FullySpecifiedName*, its six-axis colon string
> (`Fructose:Nachweis oder Schwellenwert:Zeitpunkt:Urin:Ordinal:`) — exactly one
> per concept, always different from the long common name, so `synonym` is one
> query per document and there is no `lookup` split. That makes the task
> *notation → concept*, not free text → concept, and it is lexically easy: 61% of
> queries land in the `[0.5,1)` overlap bucket and only 31 of 18,009 have no
> lexical overlap at all, against SNOMED's 23% zero-overlap. BM25 scores higher on it than on almost any
> other dataset here. Compare LOINC
> against SNOMED's synonym-driven `synonym` split, and read it per overlap
> bucket; its aggregate is not comparable to `icd10gm-de/lookup`.

**ORPHA** takes its `lookup` split from the *same* Alpha-ID-SE file as ICD-10-GM — the
"SE" is *Seltene Erkrankungen*, and field 7 of each row is its Orpha-Kennnummer. Retired
ORPHAcodes (*veraltet* / *abgelehnt* / *nicht selten in Europa*) are dropped by default,
which costs nothing: no index phrase points at one. `--keep-inactive` keeps them.

## Query splits

Two splits over one shared corpus, named for their provenance rather than numbered:

| Split | Query source | Role |
|---|---|---|
| **`lookup`** | BfArM Alpha-ID / Alphabetisches Verzeichnis | **primary** — what the terminology publishes *for* text -> code lookup, so it is the closest thing to the real query distribution. `test.tsv` aliases it. |
| **`synonym`** | ClaML Inklusiva + FHIR designations (SNOMED synonyms, LOINC FSNs) | secondary / diagnostic — human-curated, but written in classification notation (lead-term colons, `o.n.A.`, parenthetical modifiers). Covers more terminologies and more Latin/German pairs. |

They are **not** numbered tiers. The two differ in *kind* (register and provenance),
not in degree, and neither is reliably harder. The evidence used to be a
predecessor-era BioLORD/OPS flip that the current sweep no longer shows -- on
`2026.09.03-32fb0474` the `lookup` split scores higher on icd10gm-de, ops-de AND
orpha-de for biolord_bare, so that example is retired. What does hold is that two
models disagree about the same pair of splits: on orpha-de, `arctic` scores 0.8551
on `synonym` against 0.7697 on `lookup`, while `biolord_bare` on the very same
dataset scores 0.4589 against 0.7071 -- the opposite way round. Difficulty is
therefore a property of the query, not of the split. The ordinal axis that does hold is per-query **lexical overlap**,
which every query carries in its metadata and which the evaluator bins (Ngo et al.).

The splits are **not disjoint** — many index phrases restate an inclusion rubric
verbatim; `stats.json` reports the intersection as `shared_query_strings`.

Queries that merely restate their target's preferred label are **dropped** (they are
free hits for BM25 and would contradict the held-out design); `--keep-trivial` keeps
them, and `stats.json` counts them either way as `exact_title_dropped`.

## Evaluate

```sh
# a dense model on the primary split (`--split test` is the same set):
retrieval-benchmark eval --dataset datasets/icd10gm-de --split lookup \
    --model FremyCompany/BioLORD-2023-M

# the BM25 lexical baseline on the secondary split:
retrieval-benchmark eval --dataset datasets/icd10gm-de --split synonym --bm25
```

Reports nDCG / MAP / Recall / Precision / MRR at several cutoffs, plus **Hits@10 / MRR
stratified by query↔answer lexical overlap** (Ngo et al.) — where dense beats lexical
is the low-overlap bucket.

## Measuring through the deployed service

`--through-service` scores the retriever ids a running search-service publishes
(`GET /api/v1/retrievers`) instead of embedding locally:

```sh
SEARCH_SERVICE_URL=http://localhost:8080 \
uv run python scripts/sweep.py --datasets-dir datasets \
    --through-service \
    --models bm25_word bm25_3gram_wb biolord_bare_exact \
    --out results/results.jsonl --manifest results/manifest.json
```

Nothing is embedded here: the service does its own templating, query embedding and
retrieval, so a run describes the deployed system. Every query goes in with
`limit=100`, filtered to the dataset's code system and language. Ids ending in
`_exact` scan every vector the filter admits; without the suffix the HNSW graph is
walked, which the sweep measures only as a control against the scan.

Every dataset is compared against `GET /api/v1/index` before the sweep starts, and the
sweep refuses on a mismatch (`--allow-version-mismatch` overrides it and is recorded).
The manifest carries the index's identity (build timestamp, builder and core-lib
commits, code systems and versions). The service path is deterministic: two runs give
bit-identical metrics.

## In-process ClaML loading (library use)

```python
from retrieval_benchmark.sources import claml
concepts = claml.load("icd10gm", "data/.../icd10gm2026syst_claml_20250912.xml")
# {code: Concept(code, preferred, synonyms, kind)}  — post-coordinated codes expanded
```

Details + why the fat jar (not a Maven build): [`docs/tfc-bridge.md`](docs/tfc-bridge.md).

## Getting the benchmark to run fast

Two things dominate a sweep, and both are worth knowing before you start one.

**Start on an idle GPU.** `evaluate_dense` sizes the query x corpus score matrix
to a quarter of *free* VRAM, and that number decides how many chunks the corpus
is scored in. The chunk count drives beir's per-chunk Python top-k merge, which
is what actually costs time at scale — measured on snomed-de (118,790 documents
x 77,278 queries): **18 chunks 770 s, 5 chunks 331 s, 3 chunks 229 s**. A card
that already has someone else's job on it gives a smaller budget, more chunks,
and a sweep several times slower for no other reason.

```sh
nvidia-smi                      # check what is resident before starting
```

It also affects cache reuse: `--cache-dir` keys on the exact text list handed to
`encode_corpus`, which depends on the chunk layout, so a run that starts with a
fuller card chunks differently and misses entries a previous run wrote. The cache
never changes a result — it just stops helping.

**Reuse encodings, and sample queries while iterating.**

```sh
# repeat sweeps skip the encoding entirely (identical numbers, verified)
uv run python scripts/sweep.py --datasets-dir datasets --out results.jsonl

# 20% of the queries: 4.2x faster, ~1% relative on nDCG@10
uv run python scripts/sweep.py --datasets-dir datasets --out quick.jsonl \
    --sample-queries 4000
```

Sample **queries**, never the corpus: each sampled query is still scored against
every document, so the metric is the same quantity on fewer samples. Shrinking
the corpus removes distractors and inflates every score instead.

## Lexical overlap through the deployed analyzers

The builder's `overlap` in `queries.jsonl` is Ngo et al.'s word overlap: lowercased
`\w+` tokens. It was defined on English, where a compound is two words; in German
"Rückenschmerz" and "Rückenschmerzen" share no word. So the benchmark also measures
overlap **with the analyzers the index is built and searched with**:

    overlap = |A(query) ∩ A(title)| / |A(query)|        (max over the relevant titles)

| axis | retriever | analyzer (core-lib `LuceneConfig`) |
|---|---|---|
| `bm25_word` | `bm25_word` | ICU tokenizer + ICU folding, whole words, no stemming |
| `bm25_3gram_wb` | `bm25_3gram_wb` | padded character 3-grams per word (like sklearn `char_wb`) |

The `_w` variants (`bm25_word_w`, `bm25_3gram_wb_w`) weight each shared token by its
BM25 IDF over the dataset's titles. Both retrievers match any token, so on a field that
holds exactly the title, **overlap 0 means the retriever cannot return the target at
all**.

```bash
# core-lib at the INDEX's commit (index-metadata core_lib.commit):
retrieval-benchmark lexical-overlap --core-lib <commit> --dataset datasets/icd10gm-de
# or read it off a running search-service:
retrieval-benchmark lexical-overlap --index-url http://localhost:8080 --dataset datasets/icd10gm-de
```

How it stays tied to the index (`src/retrieval_benchmark/lexical_overlap.py`):

- **The tokens come from core-lib, not from Python.** core-lib is checked out at the
  given commit and built (`vendor/core-lib/<commit>/`, gitignored); its `AnalyzeCli`
  (source read from `ANALYZE_CLI_COMMIT`) is compiled against it and runs
  `LuceneConfig.getAnalyzer()` -- the wrapper the index builder writes with and the
  search-service parses queries with. Needs git, Maven and Java 21.
- **A sidecar, not the dataset.** `datasets/<name>/lexical-overlap/<commit>.jsonl`
  (per query) and `<commit>.json` (formula, fields, analyzers, their fingerprints,
  Lucene version, the dataset's `content_sha256`, the data file's sha256, the bins).
  The dataset's identity files are untouched, so the published dataset versions stay.
- **The sweep checks before it bins.** `lexical_overlap.load` refuses when there is no
  sidecar for the index's own core-lib commit, when the dataset changed after it was
  made, or when its data file was edited. Refused datasets keep every retrieval
  number and lose only `overlap_lexical`; the manifest's `lexical_overlap` records
  per dataset which commit/fields/fingerprints were used, or why not.
  `--require-lexical-overlap` makes a refusal fatal.
- `retrieval-benchmark lexical-overlap --index-dir <index> --missing` makes the
  sidecars for the index's own core-lib commit before a sweep (~2 min for all
  datasets).
- Rows carry `overlap_lexical: {bm25_word: {bin: {n, hits@10}}, bm25_3gram_wb: {...}, ...}`
  beside the word-overlap `overlap`.

Where 0 does not yet mean unreachable: the index holds one document per
*designation*, grouped by code. For a terminology whose index documents carry more
text than the dataset's title, a query can reach a concept through another
designation; the overlap is measured against the title only. The released index
holds one document per code and language, so this does not occur there.

## Test

```sh
uv run pytest                                       # everything but e2e
uv run pytest -m e2e --service-url http://localhost:8080   # against a running stack
```

A test that needs something carries a marker and fails
without it (`tests/conftest.py`): `e2e` (a running search-service; deselected by
default), `gpu` (a CUDA device), `tfc` (the tfc jar, a JVM and the ClaML excerpts in
`vendor/`; see `docs/tfc-bridge.md`), `termzilla` (a FHIR terminology server set in
`TERMZILLA_URL`; skipped when unset).
