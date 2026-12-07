# code/

The search system and benchmark the thesis measured, at the exact commits of the reported
run `idbbaef96-b39b15768-sc23592c6-r6301c102` (index `dbbaef96`, release v0.2.11).

| Folder | What | Source commit |
|---|---|---|
| `benchmark/` | Builds the BEIR datasets from the terminologies (ClaML, Alpha-ID, Orphanet, SNOMED CT, LOINC) and runs the evaluation sweep through the search service | `39b15768` |
| `core-lib/` | Shared library: embedding, text rendering (document and query templates), lexical analyzers (Java), thesis table generator | `a7f3b7ec` |
| `index-builder/` | Builds the Lucene index: one document per designation, lexical fields per language and one dense vector field per model | `89f8bd36` |
| `search-service/` | Spring Boot search API (BM25, dense, HNSW or exact, code-system and language filters) | `c23592c6` |
| `rerank-service/` | GPU service (FastAPI) for query embedding and reranking | `6301c102` |

Each folder has its own README. The history was squashed for this release; the commits
above are the ones the thesis reports.

## Models

| Retriever | Hugging Face model |
|---|---|
| BioLORD | [`FremyCompany/BioLORD-2023-M`](https://huggingface.co/FremyCompany/BioLORD-2023-M) |
| e5 | [`intfloat/multilingual-e5-large-instruct`](https://huggingface.co/intfloat/multilingual-e5-large-instruct) |
| Arctic | [`Snowflake/snowflake-arctic-embed-l-v2.0`](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) |

## External dependencies

- **tfc** (FHIR terminology converter, Apache-2.0): `benchmark/` reads ClaML and Orphanet
  through its jar at `benchmark/vendor/tfc/`; without it, run the tests with
  `pytest -m "not tfc"`.
- **FHIR terminology server** (`ValueSet/$expand` for SNOMED CT and LOINC): set
  `TERMZILLA_URL` (benchmark) or `ssb.tx-url` (search-service).
- **`gitlab-registry-lib`** (model download from a model registry), used by
  `rerank-service/` and `index-builder/`: the same models are on Hugging Face (above).
- Deployment and the web frontend are not part of this repository; hostnames in the
  code are `example.org` placeholders.

All Java code builds from Maven Central alone, once `core-lib/java-module` is installed:

```sh
(cd core-lib/java-module && mvn install -DskipTests)
(cd search-service && mvn test)
(cd index-builder && mvn -f shared-model/pom.xml install && mvn -f java/pom.xml package && mvn -f indexer/pom.xml package)
```

The Java packages are `de.conradklaus.semanticsearch.*`.

## Data

No terminology content is redistributed. ICD-10-GM, OPS, Alpha-ID, ICD-O-3 and ICF come
from [BfArM](https://www.bfarm.de) (see `benchmark/docs/downloads.md` and
`index-builder/docs/bfarm-packages.md`), Orphanet from [Orphadata](https://www.orphadata.com),
LOINC from [Regenstrief](https://loinc.org), and SNOMED CT needs a national licence.
