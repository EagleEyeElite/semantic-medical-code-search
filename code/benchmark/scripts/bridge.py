"""Bridging run: the benchmark THROUGH the deployed search-service.

For each (dataset, split, service-system) combo this calls the live service's
batch endpoint via `evaluate_search_service` and appends one JSONL record —
same shape as scripts/sweep.py plus `provenance` (index metadata incl.
embedding fingerprints), so in-process and through-the-system rows live in one
results file and are directly comparable.

Systems:
  service:WORD                  word-level Lucene BM25 (counterpart of rank_bm25)
  service:SEMANTIC              KnnFloatVectorQuery — what production serves
  service:SEMANTIC_EXACT        brute-force scan — the in-system upper bound
  service:SEMANTIC_EXACT@bare   same, against the bare-label vector field
                                (vs the enrichment-templated default field)

The SEMANTIC vs SEMANTIC_EXACT delta is the ANN recall loss; the default-field
vs @bare delta is what the embedding-input template costs or buys. Exhaustive
modes scan every vector server-side (~100-200 ms/query), so they only run where
the query count keeps that sane — WORD/SEMANTIC run everywhere requested.

    uv run python scripts/bridge.py --out sweep/results.jsonl

The ids above are defaults, and a default can go stale: an id is only available while
the embed service serves the model its vector field was embedded with. Check first and
override rather than reading a file of skips —

    uv run python scripts/bridge.py --out sweep/results.jsonl \
        --retrievers bm25_word biolord --exact-retrievers biolord_exact biolord_bare_exact
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from retrieval_benchmark.beir.builder import SPLITS
from retrieval_benchmark.eval import evaluate_search_service, stratify_by_overlap

import sys

sys.path.insert(0, str(Path(__file__).parent))
from sweep import _record  # noqa: E402  (same record shape on purpose)

# (dataset, split) matrix — includes snomed-de and loinc-de since the deployed index
# carries the SNOMED German edition and the German slice of LOINC 2.82.
FAST_COMBOS = [  # WORD + SEMANTIC — server-side cost is milliseconds per query
    ("icd10gm-de", "synonym"), ("icd10who-de", "synonym"), ("ops-de", "synonym"),
    ("icdo3-de", "synonym"), ("icf-de", "synonym"), ("orpha-de", "synonym"),
    ("orpha-de", "lookup"), ("snomed-de", "synonym"), ("loinc-de", "synonym"),
]
EXACT_COMBOS = [  # + the two exhaustive systems — full vector scan per query
    ("icdo3-de", "synonym"), ("icf-de", "synonym"), ("ops-de", "synonym"),
    ("icd10gm-de", "synonym"), ("icd10who-de", "synonym"), ("orpha-de", "synonym"),
    ("snomed-de", "synonym"), ("loinc-de", "synonym"),
]

# Which retrievers to ask for. These are ids, not models: whether an id is *available*
# depends on which model the embed service currently serves, and that changes without
# this file changing. `--retrievers` / `--exact-retrievers` override them, which is the
# difference between a bridging run that measures something and one that skips every
# vector combo and writes a file of BM25 rows. `available_retrievers` prints what the
# service will actually serve; start there.
FAST_RETRIEVERS = ["bm25_word", "biolord"]
EXACT_RETRIEVERS = ["sapbert_exact", "sapbert_bare_exact"]


def available_retrievers(base_url: str) -> set[str]:
    """Retriever ids the service will actually serve right now.

    This replaces walking the index metadata for a vector field whose variant is "bare" and
    passing that field name back as a query parameter. That heuristic was only ever correct
    because the index happened to carry one model: on a multi-model index it would just as
    happily have returned BioLORD's bare field, which the service would then have queried with
    a SapBERT query vector — producing cross-model scores that look like ordinary results and
    would have landed in results.jsonl indistinguishable from real ones.

    Asking for ids instead removes the guess: the service resolves each id to a vector field
    AND the model that field was embedded with, and only lists the ones whose fingerprints
    agree with what the embed service serves.
    """
    catalog = requests.get(f"{base_url}/api/v1/retrievers", timeout=30).json()
    return {r["id"] for r in catalog.get("retrievers", []) if r.get("available")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8080")
    ap.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Restrict to these dataset names (default: the service matrix).")
    ap.add_argument("--retrievers", nargs="*", default=FAST_RETRIEVERS,
                    help=f"Retriever ids for the fast matrix (default: "
                         f"{' '.join(FAST_RETRIEVERS)}). Ids the service does not "
                         f"currently serve are skipped with a message.")
    ap.add_argument("--exact-retrievers", nargs="*", default=EXACT_RETRIEVERS,
                    help=f"Retriever ids for the exhaustive matrix (default: "
                         f"{' '.join(EXACT_RETRIEVERS)}).")
    ap.add_argument("--workers", type=int, default=3,
                    help="Combos in flight at once. One request alternates a GPU embed "
                         "phase and a CPU scan phase; concurrent combos fill each "
                         "other's idle phase, the server arbitrates. 1 = sequential.")
    args = ap.parse_args()

    available = available_retrievers(args.base_url)
    print(f"[bridge] available retrievers: {sorted(available)}")

    def add(plan, ds, split, retriever):
        """Plan a combo only if the service will serve that retriever."""
        if retriever in available:
            plan.append((ds, split, f"service:{retriever}", {"pipeline": retriever}))
        else:
            print(f"[bridge] skipping {ds}/{split}/{retriever}: not available on this index")

    plan: list[tuple[str, str, str, dict]] = []
    for ds, split in FAST_COMBOS:
        for retriever in args.retrievers:
            add(plan, ds, split, retriever)
    for ds, split in EXACT_COMBOS:
        # Includes the bare-variant field of a model when the index carries one — that
        # pair is the measurement of what the embedding-input template costs.
        for retriever in args.exact_retrievers:
            add(plan, ds, split, retriever)
    if args.datasets is not None:
        plan = [p for p in plan if p[0] in args.datasets]

    print(f"[bridge] {len(plan)} (dataset,split,system) combos against {args.base_url}"
          f" ({args.workers} in flight)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_lock = threading.Lock()  # one JSONL line per combo, never interleaved

    def run_combo(i: int, ds: str, split: str, system: str, kw: dict) -> None:
        data_path = str(args.datasets_dir / ds)
        print(f"[bridge {i}/{len(plan)}] {ds}/{split}/{system} ...", flush=True)
        started = time.time()
        rec = {"dataset": ds, "split": split, "system": system}
        try:
            result = evaluate_search_service(data_path, split=split,
                                             base_url=args.base_url, **kw)
            strat = stratify_by_overlap(result.results, result.qrels, data_path, k=10)
            rec.update(_record(result, strat))
            print(f"[bridge {i}/{len(plan)}] {ds}/{split}/{system}"
                  f" -> nDCG@10={rec['ndcg@10']}  R@100={rec['recall@100']}"
                  f"  ({time.time() - started:.1f}s)", flush=True)
        except Exception as e:  # record the failure, keep bridging
            rec["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        with out_lock, args.out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i, (ds, split, system, kw) in enumerate(plan, 1):
            pool.submit(run_combo, i, ds, split, system, kw)
    print("[bridge] done")


if __name__ == "__main__":
    main()
