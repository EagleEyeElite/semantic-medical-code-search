"""The sweep's ICD-10-GM and SNOMED CT splits again, searched over both systems at once.

    uv run python scripts/shared-search.py --datasets-dir datasets \
        --results results/results.jsonl --out results/shared-search.jsonl

Every row of the sweep filters a query to its own coding system. A user may not
filter, and one question follows: does a model prefer one system's concepts over
another's -- BioLORD was trained with SNOMED CT and not with ICD-10-GM? This asks
the same queries of the same service with `systems` = [ICD-10-GM, SNOMED CT]
(search-service ORs the entries), and nothing else changed: the sweep's sampled
queries, limit, leave-one-out and retrievers. The other system's concepts are not
in the qrels, so each one in the top 10 counts as a miss even where it is the same
concept (SNOMED CT's "Vektorkardiogramm abnorm" for ICD-10-GM R94.3): the shared
numbers are a lower bound, and the comparison between the models is the point.

The filtered side is the sweep's own: its row (nDCG@10, Recall@100) and its ranks
(per-query.jsonl beside --results). With every retriever exact or lexical, adding a
system can only push a code down, so the relative Hits@10 loss is the share of the
filtered top-10 hits that drop out.

Writes --out, one row per (dataset, split, retriever), and shared-search-per-query.jsonl
beside it (each query's rank in the shared search). Run against the stack the sweep
measured (SEARCH_SERVICE_URL), after it. Fails on a missing row: this is a measurement
of the run, not an extra.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from retrieval_benchmark.eval.runner import (
    DATASET_CODE_SYSTEMS,
    evaluate_search_service_many,
    first_relevant_ranks,
)

#: (dataset, split) pairs measured, each over both systems: the two splits where a
#: shared search should move the numbers most (SNOMED CT has 6.9x the German
#: documents of ICD-10-GM) and least.
SPLITS = [("icd10gm-de", "lookup"), ("snomed-de", "synonym")]
SYSTEMS = [DATASET_CODE_SYSTEMS["icd10gm-de"], DATASET_CODE_SYSTEMS["snomed-de"]]
#: The retrievers of model-comparison: both lexical ones and each model's bare field.
RETRIEVERS = ["bm25_word", "bm25_3gram_wb", "e5_large_bare_exact", "arctic_bare_exact",
              "biolord_bare_exact",
              # One-off 2026-11-21 (thesis Ch. 6.3): the console's pipelines for e5 and Arctic,
              # each with its query template (frontend src/lib/pipelines.ts DENSE_PIPELINES).
              "e5_large_label_exact~e5_instruct", "arctic_bare_exact~arctic_query"]
PER_QUERY = "shared-search-per-query.jsonl"


def hits(ranks: dict, k: int = 10) -> float:
    return sum(1 for r in ranks.values() if r is not None and r <= k) / len(ranks)


def load_sweep(results: Path) -> tuple[dict, dict]:
    rows, ranks = {}, {}
    for line in results.open(encoding="utf-8"):
        r = json.loads(line)
        rows[(r["dataset"], r["split"], r["system"])] = r
    per_query = results.parent / "per-query.jsonl"
    for line in per_query.open(encoding="utf-8"):
        r = json.loads(line)
        ranks[(r["dataset"], r["split"], r["system"])] = r["ranks"]
    return rows, ranks


def row_for(key, filtered_row, filtered_ranks, shared, shared_ranks) -> dict:
    if set(shared_ranks) != set(filtered_ranks):
        raise SystemExit(f"{key}: the shared search asked other queries than the sweep")
    in_top10 = [q for q, r in filtered_ranks.items() if r is not None and r <= 10]
    dropped = [q for q in in_top10 if shared_ranks[q] is None or shared_ranks[q] > 10]
    # Exact and lexical retrievers score a document the same with or without the
    # other system beside it, so a rank can only get worse; one that improved is a
    # tie broken the other way, counted so that a real change would show.
    improved = sum(1 for q, r in filtered_ranks.items()
                   if shared_ranks[q] is not None and (r is None or shared_ranks[q] < r))
    filtered = {"ndcg@10": filtered_row["ndcg@10"], "recall@100": filtered_row["recall@100"],
                "hits@10": round(hits(filtered_ranks), 4)}
    out = {"ndcg@10": round(shared.ndcg["NDCG@10"], 4), "recall@100": round(shared.recall["Recall@100"], 4),
           "hits@10": round(hits(shared_ranks), 4)}
    return {
        "dataset": key[0], "split": key[1], "system": key[2],
        "systems": SYSTEMS,
        "sample_queries": filtered_row.get("sample_queries"),
        "limit": filtered_row.get("limit"),
        "n_queries": len(shared_ranks),
        "filtered": filtered,
        "shared": out,
        "relative": {m: round(out[m] / filtered[m] - 1, 4) if filtered[m] else None for m in out},
        "filtered_top10": len(in_top10),
        "dropped_out_of_top10": len(dropped),
        "share_dropped": round(len(dropped) / len(in_top10), 4) if in_top10 else None,
        "ranks_improved": improved,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets-dir", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True, help="the sweep's results.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--index-url", default=os.environ.get("SEARCH_SERVICE_URL"))
    ap.add_argument("--service-workers", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()
    if not a.index_url:
        sys.exit("no search-service: --index-url or SEARCH_SERVICE_URL")

    rows, ranks = load_sweep(a.results)
    out_rows, per_query = [], []
    for ds, split in SPLITS:
        keys = [(ds, split, r) for r in RETRIEVERS]
        missing = [k for k in keys if k not in rows or rows[k].get("ndcg@10") is None or k not in ranks]
        if missing:
            sys.exit(f"the sweep has no row (or no ranks) for {missing}")
        sample = {rows[k].get("sample_queries") for k in keys}
        limit = {rows[k].get("limit") for k in keys}
        if len(sample) != 1 or len(limit) != 1:
            sys.exit(f"{ds}/{split}: the sweep's rows disagree on sample_queries/limit: {sample} {limit}")
        got = evaluate_search_service_many(
            str(a.datasets_dir / ds), split=split, base_url=a.index_url,
            pipelines=RETRIEVERS, systems=SYSTEMS, sample_queries=sample.pop(),
            limit=limit.pop() or 100, batch_size=a.batch_size, workers=a.service_workers,
        )
        for k in keys:
            shared_ranks = first_relevant_ranks(got[k[2]].results, got[k[2]].qrels)
            row = row_for(k, rows[k], ranks[k], got[k[2]], shared_ranks)
            out_rows.append(row)
            per_query.append({"dataset": ds, "split": split, "system": k[2], "systems": SYSTEMS,
                              "ranks": shared_ranks})
            print(f"[shared] {ds}/{split} {k[2]:22s} nDCG@10 {row['filtered']['ndcg@10']:.3f} -> "
                  f"{row['shared']['ndcg@10']:.3f}  Hits@10 {row['filtered']['hits@10']:.3f} -> "
                  f"{row['shared']['hits@10']:.3f}  dropped {row['share_dropped']:.1%}"
                  f"  (ranks improved: {row['ranks_improved']})", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    (a.out.parent / PER_QUERY).write_text("".join(json.dumps(r) + "\n" for r in per_query),
                                          encoding="utf-8")
    print(f"[shared] wrote {a.out} and {a.out.parent / PER_QUERY}", flush=True)


if __name__ == "__main__":
    main()
