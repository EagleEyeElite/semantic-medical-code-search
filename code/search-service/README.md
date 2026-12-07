# Search service

Spring Boot backend for semantic search over FHIR terminology: BM25 and dense retrieval
over one Lucene index, with code-system and language filters.

## Prerequisites

- Java 21 and Maven
- `core-lib/java-module` installed: `(cd ../core-lib/java-module && mvn install -DskipTests)`
- A Lucene index built by `../index-builder`
- A running `../rerank-service` for query embedding (BM25 works without it)

## Running

```bash
cp .env.example .env          # set LUCENE_INDEX_DIR and EMBED_GENERATION_URL
set -a && source .env && set +a
mvn spring-boot:run
```

The application starts on `http://localhost:8080`:

```bash
curl -s "http://localhost:8080/api/v1/search?q=Bluthochdruck&limit=5"
```

## API

Everything lives under `/api/v1`. Interactive docs at
[`/api/docs`](http://localhost:8080/api/docs); the generated spec is committed as
`openapi.json` and CI fails if it drifts from the controllers.

```
POST /api/v1/search        many queries, many pipelines
GET  /api/v1/search        one query, one pipeline, same response envelope
GET  /api/v1/retrievers    which pipeline stages this deployment can run
GET  /api/v1/index         index provenance + the CodeSystem versions present
GET  /api/v1/index/identity  the provenance alone — no retriever availability
GET  /api/v1/version       what build of this service is running
GET  /api/health           liveness/readiness
```

`/api/v1/index/identity` exists because of what `/api/v1/index` costs. That
endpoint ends with `available_retrievers`, and resolving availability means
asking the embed service which models it serves — where that service is a SLURM
job started on demand, a caller who only wanted to know *which index is loaded*
has submitted a job and allocated a GPU. The identity endpoint answers the
provenance half from this process alone (the open Lucene reader and the metadata
it carries), with the same key names and shapes, so it is safe to poll on every
page load. The frontend does exactly that, to refuse searches when the index it
was built to describe is not the one deployed.

A request names one or more **pipelines**, each `expand? → retrieve → rerank?`,
and each produces its own ranked list:

```bash
curl -X POST localhost:8080/api/v1/search -H 'Content-Type: application/json' -d '{
  "queries": ["Gallenblase entfernen"],
  "retrievers": [
    "bm25_word",
    "biolord_bare_exact",
    {"retrieve": "biolord_bare_exact", "rerank": {"id": "qwen3_reranker", "candidates": 30}}
  ],
  "limit": 5,
  "systems": ["http://fhir.de/CodeSystem/bfarm/ops|2025"]
}'
```

A bare string is shorthand for `{"retrieve": "<id>"}`. Because each entry is
independent, the same retriever with and without reranking can be compared in one
request.

- **Retriever ids are server-declared** — ask `GET /api/v1/retrievers` instead of
  guessing. Which ones exist depends on the vector fields the loaded index was
  built with; which ones are *available* depends on whether the embed service can
  serve the model that field was embedded with. A mismatch makes the retriever
  unavailable with a reason rather than silently returning cross-model scores.
- **`limit` counts concepts.** The index holds one document per designation; the
  service handles the over-fetch.
- **`rerank`** is either a reranker id or `{"id": …, "candidates": N}`.
  `candidates` sizes the pool it reorders and lives inside it, because a
  cross-encoder can only permute what retrieval handed it — reranking a pool the
  size of `limit` cannot improve anything. Retrieve wide, rerank down.
- **`systems`** is a FHIR canonical filter: `url` or `url|version`. The versions
  actually present are listed by `GET /api/v1/index`.
- **Scores are not comparable across retrievers** (`bm25` vs `cosine`); each
  pipeline result says which it is.
