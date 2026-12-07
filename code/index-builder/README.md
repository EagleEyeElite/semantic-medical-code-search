# Lucene Index Builder

Reads the FHIR terminology packages, embeds every designation with the three models
(BioLORD-2023-M, multilingual-e5-large-instruct, Snowflake Arctic Embed L v2.0) and
builds one Lucene index with lexical fields per language and one dense vector field
per model and text variant.

## Prerequisites

- `../core-lib` (this repository's `code/core-lib`)
- Python 3.12 with [uv](https://docs.astral.sh/uv/), Java 21 and Maven
- One or more CUDA GPUs for the embedding step
- The BfArM FHIR terminology packages as `.tgz` files in `input/`; how to download
  them: [`docs/bfarm-packages.md`](docs/bfarm-packages.md)

## Build

```bash
# Build core-lib + java + indexer in one shot (no mvn install needed)
mvn -f dev-pom.xml compile

# Run the complete workflow
uv run lucene-index-builder

# Multi-GPU embedding + multi-CPU indexing (defaults auto-detect; explicit override):
uv run lucene-index-builder --gpus 4 --cpus 16
```

The embeddings are deterministic across parallelism levels: texts are
pre-grouped into fixed batches before being sharded across GPUs, so a run with
`--gpus 1` produces the same vectors as `--gpus N`. The index is not
byte-reproducible and never was: every indexing thread hands documents to the
`IndexWriter` (`--indexing-mode parallel`, the default since 2026-10-21), so
document ids follow completion order, and even the old single-threaded
`ordered` mode lands in a different segment layout from run to run because
merges run concurrently. Same documents, same terms, same vectors; the
approximate-search graphs differ, and the benchmark measured what that is
worth -- at most 0.003 nDCG@10 on a 938-query split, the same between two
`ordered` builds as between `ordered` and `parallel`.
Merges build each HNSW graph with `--cpus / 2` threads
(`SSB_HNSW_MERGE_WORKERS`), which gives graphs as good as `ordered`'s;
`SSB_FORCE_MERGE_SEGMENTS=1` merges the index into one segment (much faster
ANN, off by default).
Defaults: `--gpus` = `SSB_GPU_COUNT` env → `torch.cuda.device_count()`;
`--cpus` = `SSB_CPU_COUNT` env → `sched_getaffinity()` .

After changing any Java code, just re-run `mvn -f dev-pom.xml compile` (or
`mvn -f dev-pom.xml compile -pl java` / `-pl indexer` for a single module).
Python prepends `target/classes` to the classpath, so compiled changes are
picked up immediately without rebuilding the fat JAR.

**Dependency classpath caching:** On first run (or when `pom.xml` changes),
Python auto-resolves the full dependency classpath via the `dev-pom.xml` reactor
and caches the result in `java/target/dev-classpath.txt` /
`indexer/target/dev-classpath.txt`. This uses Maven workspace resolution so
`semsearch-core` is resolved directly from `../core-lib/java-module/target/` —
no `mvn install` into `~/.m2` is needed for core-lib.

**First-time only:** `mvn -f dev-pom.xml compile` will download all dependencies
(all from Maven Central) into `~/.m2`. No separate install step needed.

## Embedding models

The models are loaded from a model registry through `gitlab-registry-lib`; the same
checkpoints are on Hugging Face (see `../README.md`). `--model-version` pins a version.

## The index phase, on its own

Two settings move segment layout, and segment layout decides approximate recall
(`LuceneConfig` puts it at ~3.3 points of recall@10 between a 16 MB and a
1024 MB buffer): `ssb.ram-buffer-mb` and `ssb.indexing-mode`. Neither can be
settled by a build-time number alone.

```sh
scripts/bench-lucene.py --commit-interval 1000       # time the phase alone,
scripts/bench-lucene.py --commit-interval 0          #   against existing CSVs
scripts/ann-recall.py --index /tmp/lucene-index/index \
    --field embedding.<model>.<variant> --queries 2000   # what it cost in recall
```

## Development

Linting, formatting, type checking, Security check and testing with coverage, SBOM generation:
```bash
uv run ruff format
uv run ruff check
uv run mypy src
uv run bandit -r src -c pyproject.toml
uv run pytest
uv run cyclonedx-py environment -o sbom.json
```
