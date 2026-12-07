# live-examples

Queries against the deployed search system, saved as dated snapshots, and the Ch. 6
tables rendered from them.

```
python render.py data/2026-11-20T1014Z     # tables/*.tex (all three, incl. latency)
python render.py data/2026-11-21T1604Z     # tables/live-star.tex, tables/live-bruch.tex
cp tables/*.tex ../../thesis/assets/tables/    # by hand, like every generated figure
```

| file | what |
|---|---|
| `examples.toml` | what was asked: the example queries (retrievers, filter, limit, expected codes, which table) and the latency run |
| `data/<UTC time>/` | one snapshot: `examples.json`, `latency.json` (if measured) and `manifest.json` |
| `render.py` | writes the table bodies `tables/live-star.tex`, `tables/live-bruch.tex`, `tables/query-latency.tex`. It checks every file's sha256 against the manifest first |

The thesis `\input`s the table bodies from `assets/tables/`; caption and label stay in
`chapters/06-results.tex`.

| thesis | table file | snapshot used |
|---|---|---|
| `tab:live-star`, `tab:live-bruch` (`sec:live-system-examples`) | `live-star.tex`, `live-bruch.tex` | `data/2026-11-21T1604Z` |
| `tab:query-latency` (`sec:cost-latency`) | `query-latency.tex` | `data/2026-11-20T1014Z` (SNOMED CT filter, console pipelines) |

**The snapshots are the record.** The deployed system changes with every release, so the
numbers cannot be fetched again later. Each thesis number cites a snapshot.

## The manifest

`manifest.json` records the state of the system at fetch time:

- `index`, documents, languages, build time, builder, core-lib and search-service commits
  (from `GET /api/v1/index`)
- `frontend`: the frontend image tag
- `v`: the console link's build id, computed like the frontend (`src/lib/build-id.ts`): the
  first 6 base36 characters of the djb2 hash of `"<frontend>-<builder>|<build time>"`.
  `v_expands_to` stores that string.
- `sha256` of every data file.

## Snapshots

Both snapshots: index `dbbaef96` (v0.2.11; 711,406 documents, 222,864 German), built
2026-11-10T15:50:32Z, builder `89f8bd36`, core-lib `a7f3b7ec`, search-service `c23592c6`,
frontend `b7664569`, `v=10ynm7`.

- **`data/2026-11-20T1014Z`**: examples and latency. The latency run is filtered to SNOMED CT
  (the largest single system, the worst case of filtered search) and uses the console's
  pipelines with their query templates (`retriever~template` in `examples.toml`):
  `biolord_bare`, `arctic_bare~arctic_query`, `e5_large_label~e5_instruct`. Five latency
  runs 60 s apart, the retriever order rotated from run to run, pooled into `raw`
  (n = 150 per retriever); `per_run` keeps each run's medians.
- **`data/2026-11-21T1604Z`**: examples only, same system state.

`render.py` needs only the standard library (Python 3.11+).
