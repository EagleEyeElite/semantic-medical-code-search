"""Run a system × dataset × split evaluation sweep and record results as JSONL.

Iterates every built dataset (folders under --datasets-dir), every available qrels
split (lookup/synonym), and every system (BM25 + the given dense models), writing one
result record per combo to --out incrementally (so a crash keeps prior results).
Each record has the headline metrics plus Hits@10 stratified by lexical overlap.

    uv run python scripts/sweep.py --datasets-dir datasets --out sweep-results.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import urllib.error
import urllib.request

from retrieval_benchmark.beir.builder import SPLITS
from retrieval_benchmark.datasets import (
    CROSS_LINGUAL,
    DATASET_CODE_SYSTEMS,
    DATASET_LANGUAGES,
    dataset_languages,
    terminology_version_of,
)
from retrieval_benchmark.eval import (
    evaluate_bm25,
    evaluate_dense,
    evaluate_search_service,
    evaluate_search_service_many,
    stratify_by_overlap,
)
from retrieval_benchmark.eval import ann_control
from retrieval_benchmark.eval.runner import first_relevant_ranks, stratify_fine, take_timings
from retrieval_benchmark.eval.compatibility import check_dataset_against_index, enforce
from retrieval_benchmark import lexical_overlap
from retrieval_benchmark.provenance import PhaseTimer, project_version, run_provenance
from retrieval_benchmark.resources import ResourceLog, ServicePoller

DENSE_MODELS = [
    "intfloat/multilingual-e5-small",
    "FremyCompany/BioLORD-2023-M",
    "intfloat/multilingual-e5-large-instruct",
]

_OVERLAP_BUCKETS = ["0.0  (no overlap)", "(0, 0.5)", "[0.5, 1.0)", "1.0  (full overlap)"]


def _splits(dataset_dir: Path) -> list[str]:
    qd = dataset_dir / "qrels"
    return [p.stem for p in sorted(qd.glob("*.tsv")) if p.stem in SPLITS]


def _strata(strat) -> dict:
    return {
        b: {"n": strat[b]["n"], "hits@10": round(strat[b]["hits"] / strat[b]["n"], 4)}
        for b in _OVERLAP_BUCKETS if b in strat and strat[b]["n"]
    }


def _record(result, strat) -> dict:
    def at(d, k):
        return round(d.get(k, 0.0), 4)
    rec = {
        "n_docs": result.n_docs, "n_queries": result.n_queries,
        "ndcg@10": at(result.ndcg, "NDCG@10"), "ndcg@100": at(result.ndcg, "NDCG@100"),
        "recall@10": at(result.recall, "Recall@10"), "recall@100": at(result.recall, "Recall@100"),
        "mrr@10": at(result.mrr, "MRR@10"), "map@10": at(result.map, "MAP@10"),
    }
    if strat:
        rec["overlap"] = _strata(strat)
    # Present on service-backed results: index metadata (embedding fingerprints,
    # build timestamp), mode, base URL. Ties the record to an index version.
    if getattr(result, "provenance", None):
        rec["provenance"] = result.provenance
    return rec


#: Filled in by `available_retrievers`, recorded in the manifest. A published
#: run that lists seven retrievers must not leave a reader concluding the
#: deployment has only seven; this says what it could not measure, and why.
_UNAVAILABLE: list[dict] = []


def available_retrievers(base_url: str) -> list[str]:
    """Every retriever the deployment currently serves, in the order it lists them.

    Asked rather than configured. A hard-coded list here would be a second place
    that has to be edited when a retriever is added, and the failure mode is
    silent: the sweep keeps succeeding and simply stops measuring the new one.

    Unavailable retrievers are skipped, not measured and recorded as zero — a
    vector retriever whose GPU is asleep would otherwise publish nDCG 0.0 and
    read as a catastrophic regression rather than as a sleeping GPU.
    """
    url = f"{base_url.rstrip('/')}/api/v1/retrievers"
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.load(response)
    entries = payload if isinstance(payload, list) else payload.get("retrievers", [])
    ids = [e["id"] for e in entries if e.get("available", True)]
    # Which of these a dataset is swept with is decided by select_systems():
    # the exhaustive twins everywhere, the ANN twin only as a control.
    # A sweep that finds NO vector retriever available is not a measurement of
    # the system, whatever else it is: it published 30 rows of three lexical
    # systems once (2026.09.06-a0a7c370), paired with an index of five models.
    # Refuse rather than record. SWEEP_ALLOW_LEXICAL_ONLY=1 for a run that
    # means it.
    if not any(e.get("kind") == "vector" for e in entries if e.get("available", True)) and any(
        e.get("kind") == "vector" for e in entries
    ) and os.environ.get("SWEEP_ALLOW_LEXICAL_ONLY") != "1":
        reasons = {e["id"]: e.get("reason") for e in entries if e.get("kind") == "vector"}
        raise SystemExit(
            "[sweep] every vector retriever is unavailable; not measuring a system that is not up:\n  "
            + "\n  ".join(f"{k}: {v}" for k, v in reasons.items())
        )

    # Keep the service's own reason verbatim. On this deployment it is not a
    # sleeping GPU at all — the index carries vector fields for models the
    # embed-service does not serve, so those retrievers can never answer — and
    # a run recording only "unavailable" would leave that indistinguishable from
    # a GPU that happened to be cold when the sweep started.
    _UNAVAILABLE.clear()
    _UNAVAILABLE.extend(
        {"id": e["id"], "reason": e.get("reason") or (e.get("details") or {}).get("reason")}
        for e in entries if not e.get("available", True)
    )
    if _UNAVAILABLE:
        print(f"[sweep] not measuring ({len(_UNAVAILABLE)} unavailable): "
              f"{', '.join(u['id'] for u in _UNAVAILABLE)}", flush=True)
        first = next((u["reason"] for u in _UNAVAILABLE if u["reason"]), None)
        if first:
            print(f"[sweep]   because: {first}", flush=True)
    print(f"[sweep] measuring what {base_url} serves: {', '.join(ids)}", flush=True)
    return ids


def select_systems(available: list[str], dataset: str, args) -> list[str]:
    """The retrievers this dataset is swept with, from what the deployment serves.

    The exhaustive scan (``*_exact``) is the row worth publishing: it is a
    property of the embedding and the index's content alone, deterministic,
    and what one run is compared with the next on. The ANN id is the graph,
    which is rebuilt with every index and walked with whatever beam the
    search-service asks for -- and under ``vector_mode=named`` (runner.py) it
    is measured as such, so its row moves for reasons that are not the model.
    Before 2026-09-16 both ids were one scan under two names (every sweep
    query carries a system filter, and the service substituted the scan for
    both); the 2026-09-21 run measured them apart for the first time and found
    every difference on ops-de and snomed-de, none elsewhere, at the cost of
    every ANN row being a second filtered vector search over the same corpus.

    So ``--vector-rows exact`` (the default) sweeps the lexical retrievers and
    every ``_exact`` id on every dataset, and adds the ANN twin of each
    ``--ann-control`` retriever on the ``--ann-control-datasets`` only. That
    pair is the control: its delta is the ANN recall loss at this depth, the
    manifest records it (``ann_control``) and CI refuses to publish a run whose
    control is outside the tolerance. ``ann`` is the mirror image for a run that
    wants the served graph's numbers everywhere; ``all`` is every id everywhere,
    the shape of the runs up to 2026.09.21-40493773.
    """
    lexical = [i for i in available if not _is_vector(i)]
    vector = [i for i in available if _is_vector(i)]
    if args.vector_rows == "all":
        chosen = list(available)
    elif args.vector_rows == "exact":
        chosen = lexical + [i for i in vector if ann_control.is_exact(i)]
    else:
        chosen = lexical + [i for i in vector if not ann_control.is_exact(i)]
    if dataset in args.ann_control_datasets:
        for retriever in args.ann_control:
            for twin in (retriever, ann_control.exact_twin(retriever)):
                if twin in available and twin not in chosen:
                    chosen.append(twin)
    # In the deployment's own order, so the rows read the way /pipelines does,
    # and under `exact` (the published shape) each exhaustive scan followed by
    # its query-template rows.
    out = []
    for i in available:
        if i in chosen:
            out.append(i)
            if args.vector_rows == "exact":
                out.extend(query_template_rows(i))
    return out


#: The query templates published beside the bare query (v0.2.11): each
#: model's exhaustive scans of all three fields, searched once more with the
#: query side its card on the console uses (`retriever~template`, a template
#: of the rerank-service's QUERY_TEMPLATES). From the query-prefix study
#: (deployment/experiments/query-prefix): arctic +0.020 with arctic_query on
#: the bare field, e5-large +0.048 with e5_instruct on the label field.
QUERY_TEMPLATES = {
    "arctic_bare": "arctic_query",
    "arctic_label": "arctic_query",
    "arctic": "arctic_query",
    "e5_large_bare": "e5_instruct",
    "e5_large_label": "e5_instruct",
    "e5_large": "e5_instruct",
}


def query_template_rows(retriever: str) -> list[str]:
    """The ``retriever~template`` rows swept beside an exhaustive scan."""
    if not ann_control.is_exact(retriever):
        return []
    template = QUERY_TEMPLATES.get(retriever.removesuffix("_exact"))
    return [f"{retriever}~{template}"] if template else []


#: The lexical retrievers: the in-process BM25 baseline and every bm25_* retriever
#: the deployment serves (bm25_word, bm25_3gram_wb).
LEXICAL_RETRIEVERS = {"BM25"}


def _is_vector(retriever: str) -> bool:
    return not (retriever in LEXICAL_RETRIEVERS or retriever.startswith("bm25_"))


def _through_service(args, ds, split, todo):
    """One pass of requests for every system in ``todo``, degrading to one at a time.

    Batching costs resilience if it is left as-is: the sweep's whole design is that a
    failure loses ONE measurement and the run continues, and a batch that raises loses
    twenty-three. One bad retriever id, one 400 from the service, and a split that was
    twenty-two good rows away becomes twenty-three errors.

    So the batch is tried first, and if it raises, each system is measured on its own.
    That is slower exactly when something is already wrong, which is the right place to
    spend the time: the retry names the system that failed instead of implicating all
    of them.
    """
    # Ask for fewer queries per request, never fewer systems, when the request is simply
    # too big. A request costs the server roughly queries x retrievers, and the ingress
    # caps how long one may take: at 256 queries x 23 retrievers over SNOMED, the route
    # answered 504 Gateway Time-out at its 120 s limit. Halving the chunk halves the work
    # in one request without giving up the thing that made it fast -- the shared query
    # embedding, which is per request and not per query.
    chunk = 256
    while True:
        try:
            got = evaluate_search_service_many(
                str(ds), split=split, base_url=args.index_url,
                pipelines=list(todo), sample_queries=args.sample_queries,
                workers=args.service_workers, limit=args.limit, batch_size=chunk,
                leave_one_out=not getattr(args, "no_leave_one_out", False),
                languages=getattr(args, "languages", None),
            )
            return {s_: got[s_] for s_ in todo}
        except Exception as batch_error:
            if len(todo) == 1:
                raise
            too_big = ("504" in str(batch_error) or "timeout" in str(batch_error).lower()
                       or "timed out" in str(batch_error).lower())
            if too_big and chunk > 16:
                chunk //= 2
                print(f"    .. the request was too big for the gateway; retrying at "
                      f"{chunk} queries per request", flush=True)
                continue
            print(f"    !! the batch failed ({type(batch_error).__name__}: {batch_error}); "
                  f"re-measuring {len(todo)} systems one at a time to find out which",
                  flush=True)
            break

    out, failures = {}, []
    for one in todo:
        try:
            out[one] = evaluate_search_service_many(
                str(ds), split=split, base_url=args.index_url,
                pipelines=[one], sample_queries=args.sample_queries,
                workers=args.service_workers, limit=args.limit,
                leave_one_out=not getattr(args, "no_leave_one_out", False),
                languages=getattr(args, "languages", None),
            )[one]
        except Exception as e:
            failures.append(f"{one}: {type(e).__name__}: {e}")
    if not out:
        raise RuntimeError("; ".join(failures))
    for f in failures:
        print(f"    !! {f}", flush=True)
    return out


#: An OpenShift route. Not a hostname this repository owns -- it is where every
#: environment of this project is exposed, and the only thing a sweep can reach
#: it through.
_INGRESS_SUFFIX = ".apps.example.org"


def _refuse_ingress(args, ap) -> None:
    """Refuse to measure through an OpenShift route.

    A sweep through the ingress is not a slower version of the same
    measurement, it is a measurement of the ingress. Three things make it so,
    and none of them is retrieval:

    * The route cuts every request at 120 s
      (``haproxy.router.openshift.io/timeout`` in the deployment chart). One
      batched request -- fifteen retrievers over 256 queries -- asks for
      roughly 510 s of work on the largest split, so it can only ever 504.
    * The pod is capped at one CPU, and ``SearchService`` derives its batch
      pool as ``max(2, availableProcessors() - 4)``. That is two threads at a
      4-core limit and two threads at a 1-core limit, so the number it logs
      did not change when the cores did.
    * Nothing tells the service the client gave up. An abandoned batch runs to
      completion, and the retry ladder queues behind its own wreckage.

    On this node instead: 29.0 min against 49.7, every nDCG@10 identical, and
    the resource profile (slurm-monitor, started by the cluster launcher) is of the
    machine actually doing the work rather than an idle client. the cluster launcher starts the stack and exports
    ``SEARCH_SERVICE_URL`` pointing at the localhost port it chose.

    ``$SEARCH_SERVICE_URL`` is checked and not just ``--index-url``, because
    that is where it comes from: ``--index-url`` defaults from the environment,
    and a project-level CI variable is inherited by every job whether or not
    the job's author meant it to be.
    """
    from urllib.parse import urlparse

    url = args.index_url
    if not url:
        return
    host = (urlparse(url).hostname or "")
    if not host.endswith(_INGRESS_SUFFIX):
        return
    if args.allow_ingress:
        print(f"[sweep] WARNING: measuring through the route at {host} "
              f"(--allow-ingress); this run cannot be published", flush=True)
        return
    ap.error(
        f"refusing to measure through the OpenShift route at {host}.\n"
        "  A sweep through the ingress measures the ingress: a 120 s route "
        "timeout against a\n"
        "  batched request that needs ~510 s, on a pod capped at one CPU, with "
        "no cancellation\n"
        "  when the client gives up. Run the search-service next to the sweep\n"
        "  instead and point SEARCH_SERVICE_URL at it.\n"
        "\n"
        "  --allow-ingress overrides this; the manifest records it."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", nargs="*", default=None,
                    help="What to measure. In-process these are HuggingFace model "
                         "ids (default: DENSE_MODELS). With --through-service they "
                         "are retriever ids the service publishes, and the default "
                         "is EVERY retriever it currently reports as available — "
                         "because a run that describes a deployment should describe "
                         "the whole of it, not a list written down somewhere else "
                         "that drifts as the deployment changes.")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Restrict to these dataset folder names (default: all).")
    ap.add_argument("--languages", nargs="+", default=None, metavar="LANG",
                    help="Search every dataset in these designation languages (e.g. "
                         "`de en`, the frontend's \"both\") instead of each dataset's own "
                         "(datasets.DATASET_LANGUAGES). For comparing a merged search with "
                         "a single language; recorded in the manifest.")
    ap.add_argument("--no-bm25", action="store_true")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--cache-dir", default=".cache/embeddings",
                    help="Where to cache encoded corpora and query sets. A sweep "
                         "re-encodes the same texts every run and that is most of "
                         "its wall time; pass --no-cache to force fresh encoding.")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--sample-queries", type=int, default=None, metavar="N",
                    help="Score only N queries per split, chosen deterministically. "
                         "The CORPUS is never sampled -- shrinking it removes "
                         "distractors and inflates every score. This just measures "
                         "the same quantity on fewer samples.")
    ap.add_argument("--encode-block-size", type=int, default=None, metavar="N",
                    help="Encode the corpus in fixed blocks of N, independently of "
                         "how beir chunks it for scoring. beir derives its chunk size "
                         "from FREE VRAM and uses the same number for both, so the "
                         "embedding cache keys on how full the card happened to be — "
                         "and an 11 GB SLURM card and a 48 GB workstation can never "
                         "share one. Fixing the encode block decouples them. Changes "
                         "the vectors in their last bits (sentence-transformers "
                         "length-sorts within a call); measured not to move a metric, "
                         "which is why it is opt-in and verified rather than assumed.")
    # Defaulted from the environment so a wrapper that STARTS the service can
    # hand its address over. the cluster launcher brings the search-service up
    # inside the allocation and only then knows which port it took, which is
    # after the command line has been written -- and a flag that has to be
    # expanded before the value exists is a flag that silently expands to empty.
    ap.add_argument("--index-url", default=os.environ.get("SEARCH_SERVICE_URL") or None,
                    metavar="URL",
                    help="Base URL of a deployed search-service, e.g. "
                         "https://search-service-…/. Its GET /api/v1/index is "
                         "compared against every dataset about to be measured, and "
                         "the comparison is recorded in the manifest. Without it a "
                         "run cannot be attributed to an index at all: the metrics "
                         "still come out, they are just lower than they should be "
                         "when the dataset grades codes the index does not hold, and "
                         "nothing distinguishes that from a retrieval result. "
                         "Defaults to $SEARCH_SERVICE_URL.")
    ap.add_argument("--allow-ingress", action="store_true",
                    help="Measure through an OpenShift route anyway. Recorded in the "
                         "manifest, and the publish step refuses to publish a run "
                         "that used it. See _refuse_ingress for why the default is no.")
    ap.add_argument("--require-lexical-overlap", action="store_true",
                    help="Fail instead of recording it when a dataset has no "
                         "analyzer overlap for the index's core-lib commit "
                         "(see lexical_overlap.py).")
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="Measure anyway when a dataset and the index disagree. "
                         "Recorded in the manifest, and the publish step refuses "
                         "to publish a run that used it — a result produced this way "
                         "must never be mistaken for a matched one.")
    ap.add_argument("--through-service", action="store_true",
                    help="Measure THROUGH the deployed search-service instead of in "
                         "process: its Lucene index, its analyzers, its embedding "
                         "pipeline, its ANN graph. This is what a published run should "
                         "be — it describes the deployment rather than the pipelines in "
                         "isolation, and nothing is embedded locally, so templating and "
                         "prefixing stop being this repository's problem. Requires "
                         "--index-url. --models then names retriever ids the service "
                         "publishes (GET /api/v1/retrievers), not HuggingFace models.")
    ap.add_argument("--no-leave-one-out", action="store_true",
                    help="Through the service, let each query find its own designation "
                         "again, as every run before 2026-09-27 did (fa80560): SNOMED "
                         "CT's synonym split then scores ~1.0. Only for measuring "
                         "against those runs -- the manifest records leave_one_out "
                         "false; do not publish what it measures.")
    ap.add_argument("--resources", type=Path, default=None, metavar="DIR",
                    help="Poll the services' own /metrics once a second into "
                         "DIR/services.jsonl and append one event per measurement to "
                         "DIR/events.jsonl. The machine itself -- the job's CPU, "
                         "memory and every card -- is the cluster's slurm-monitor, "
                         "which the cluster launcher starts on DIR around the sweep "
                         "(RESOURCES_DIR), and whose figure (`slurm-monitor plot DIR`) "
                         "draws the services' work and this process from "
                         "DIR/series.jsonl, written at the end.")
    ap.add_argument("--resume", action="store_true",
                    help="Skip (dataset, split, system) combinations already present in --out "
                         "without an error. For continuing a sweep that was interrupted; only "
                         "meaningful when the earlier rows describe the same deployment.")
    ap.add_argument("--service-batch", dest="service_batch",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="With --through-service, ask for every retriever in ONE request per "
                         "(dataset, split) instead of one request per retriever. The service "
                         "embeds a query once per distinct MODEL and then runs the pipelines "
                         "over the shared vectors, so asking one at a time re-embeds the same "
                         "query for every variant of the same model -- four of them in this "
                         "matrix. Measured on the deployed int service, 256 ICD-10-GM queries: "
                         "57.7 s split across 23 requests, 41.4 s as one. Identical numbers "
                         "either way; --no-service-batch restores the old request pattern for "
                         "comparison.")
    ap.add_argument("--limit", type=int, default=100, metavar="N",
                    help="Retrieval depth asked of the service, in concepts. It decides "
                         "the ANN beam too (search-service walks the graph with "
                         "max(ssb.ann-min-k, ssb.ann-beam-factor x limit x overfetch) "
                         "candidates), so the ANN control's delta is a function of this "
                         "number: at 100 the 2026-09-21 run put biolord_bare within 0.0011 "
                         "of its scan. The FHIR facade in front of the service caps _count "
                         "at 10, so --limit 10 is the depth a real request runs at."
                    )
    ap.add_argument("--vector-rows", choices=("exact", "ann", "all"), default="exact",
                    help="Which vector retrievers every dataset is swept with, through the "
                         "service: `exact` (default) the exhaustive-scan ids, `ann` the "
                         "graph ids, `all` both. The exhaustive rows are the published "
                         "numbers -- deterministic, a property of the embedding alone; "
                         "the ANN rows are the graph and cost a second filtered vector "
                         "search each. See select_systems().")
    ap.add_argument("--ann-control", nargs="*", default=list(ann_control.DEFAULT_CONTROL),
                    metavar="RETRIEVER",
                    help="ANN retrievers measured beside their _exact twin on the control "
                         "datasets, whatever --vector-rows says. Their delta is the ANN "
                         "recall loss at --limit; the manifest records it and "
                         "scripts/check-ann-control.py refuses a run outside the "
                         "tolerance. Default: %(default)s.")
    ap.add_argument("--ann-control-datasets", nargs="*",
                    default=list(ann_control.DEFAULT_CONTROL_DATASETS), metavar="DATASET",
                    help="Where the control pair is measured: the corpora big enough for "
                         "the beam to miss something. Default: %(default)s.")
    ap.add_argument("--ann-tolerance", type=float, default=ann_control.DEFAULT_TOLERANCE,
                    help="How far the control's ANN row may sit from its exhaustive twin "
                         "on any metric before the run is not a description of a working "
                         "graph. Recorded in the manifest. Default: %(default)s.")
    ap.add_argument("--service-workers", type=int, default=1, metavar="N",
                    help="Request batches in flight at once, with --through-service. A request "
                         "alternates an embed phase (the service's GPU, through slurm-proxy) "
                         "and a search phase (its CPU), so concurrent batches fill each "
                         "other's idle half. 1 keeps the load pattern of a single client.")
    ap.add_argument("--expect-datasets-version", default=None, metavar="VERSION",
                    help="The datasets version every published dataset swept must be "
                         "(default: SLURM_DATASET_VERSION, else datasets.version). A "
                         "dataset whose metadata names another version, or whose files "
                         "are not its digest, is refused. One without metadata is a "
                         "local build: measured, and recorded as one.")
    ap.add_argument("--manifest", type=Path, default=None, metavar="PATH",
                    help="Write a run manifest here: every fact that could have "
                         "moved a number (benchmark commit, uv.lock hash, decisive "
                         "package versions, machine and GPU count, per-dataset "
                         "provenance) alongside the results themselves. This is what "
                         "gets published; results.jsonl without it is a number "
                         "nobody can attribute.")
    args = ap.parse_args()
    _refuse_ingress(args, ap)

    dirs = sorted(p for p in args.datasets_dir.iterdir()
                  if p.is_dir() and (p / "corpus.jsonl").exists())
    if args.datasets:
        dirs = [p for p in dirs if p.name in set(args.datasets)]

    _check_datasets_published(args, dirs)

    # Before any GPU time is spent: does the index hold what these datasets
    # grade against? A mismatch found here costs a minute; found afterwards it
    # costs the sweep, and found never it costs a published number that is a
    # version mismatch wearing the shape of a retrieval result.
    index_info, compatibility = _check_index(args, dirs)
    lexical_maps, lexical_records = _check_lexical_overlap(args, dirs, index_info)
    _write_overlap_values(args, dirs, index_info, lexical_maps)

    if args.through_service and not args.index_url:
        ap.error("--through-service needs --index-url: there is nothing to measure through")

    # Through the service, "system" means a retriever id the deployment
    # publishes, not a HuggingFace model — and BM25 is one of those ids rather
    # than an in-process baseline, so it is not prepended here.
    # Per dataset, because the ANN control is measured on some datasets and not
    # others (select_systems). `systems` stays the union: what the run measured.
    if args.through_service:
        if args.models:
            # Asked for by name: measured as asked, on every dataset. The
            # selection rule is for the discovered list, where "everything the
            # deployment serves" would otherwise mean every ANN twin too.
            systems_for = {p.name: list(args.models) for p in dirs}
        else:
            available = available_retrievers(args.index_url)
            systems_for = {p.name: select_systems(available, p.name, args) for p in dirs}
            left_out = sorted(set(available) - {s_ for v in systems_for.values() for s_ in v})
            if left_out:
                print(f"[sweep] not swept (--vector-rows {args.vector_rows}): "
                      f"{', '.join(left_out)}", flush=True)
            for p in dirs:
                control = [s_ for s_ in systems_for[p.name]
                           if s_ in args.ann_control and p.name in args.ann_control_datasets]
                if control:
                    print(f"[sweep] ANN control on {p.name}: "
                          + ", ".join(f"{c} vs {ann_control.exact_twin(c)}" for c in control),
                          flush=True)
    else:
        models = DENSE_MODELS if args.models is None else list(args.models)
        systems_for = {p.name: ([] if args.no_bm25 else ["BM25"]) + list(models) for p in dirs}
    systems = []
    for p in dirs:
        systems.extend(s_ for s_ in systems_for[p.name] if s_ not in systems)
    if not systems:
        raise SystemExit("[sweep] nothing to measure")
    combos = [(p, s, sysname) for p in dirs for s in _splits(p) for sysname in systems_for[p.name]]
    print(f"[sweep] {len(dirs)} datasets, {len(combos)} (dataset,split,system) combos", flush=True)

    # Started before any work, so the manifest's wall time covers the run and
    # not just the part after the first dataset loaded.
    timer = PhaseTimer()
    rows: list[dict] = []
    resources = ResourceLog()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # What a previous attempt already measured, when --resume is given.
    #
    # A full sweep is 207 measurements and about ten hours. Without this, any
    # interruption — a GPU job hitting its wall clock, a network blip, a laptop
    # closing — costs the whole run, which in practice means nobody restarts it
    # and the published numbers stay old. The output is JSONL and append-only,
    # so the rows that survived an interruption are exactly the rows to skip.
    #
    # Off by default: silently reusing yesterday's rows is how a "run" becomes a
    # collage of several deployments. Asking for it is stating that the earlier
    # rows describe the same system.
    done: set[tuple[str, str, str]] = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not row.get("error"):
                done.add((row["dataset"], row["split"], row["system"]))
        if done:
            print(f"[sweep] resuming: {len(done)} of {len(combos)} already measured", flush=True)

    # Combos that share one pass of requests. Through the service every retriever of a
    # (dataset, split) can travel in the same request, so the unit of work is the split and
    # not the (split, system) pair; in process each model is its own encode and nothing
    # folds. A group is measured together and still writes one row per system.
    if args.through_service and args.service_batch:
        groups: list[tuple[Path, str, list[str]]] = []
        for p_ds in dirs:
            for sp in _splits(p_ds):
                groups.append((p_ds, sp, list(systems_for[p_ds.name])))
    else:
        groups = [(p_ds, sp, [sysname]) for p_ds in dirs for sp in _splits(p_ds)
                  for sysname in systems_for[p_ds.name]]

    # Warm the service before anything is timed or recorded.
    #
    # The embed service loads a model the first time one is asked for, and a batch that
    # arrives during that load fails the WHOLE request -- the first split of a run against
    # a cold deployment came back "the embed service did not return vectors for model
    # 'Snowflake-snowflake-arctic-embed-l-v2.0'" and fell back to measuring twenty-three
    # systems one at a time, which is correct and slow. One throwaway query per system
    # costs a few seconds and skips that.
    #
    # Never fatal: if this fails, the run proceeds and the per-group error handling deals
    # with whatever is actually wrong. A warm-up that could fail a sweep would be worse
    # than the cold start it prevents.
    if args.through_service and systems:
        print(f"[sweep] warming {len(systems)} retrievers ...", flush=True)
        import requests

        # One at a time, and twice. Loading a model into the embed service fails
        # intermittently -- "Cannot copy out of meta tensor; no data!", the accelerate
        # meta-device path that core-lib's embedder already documents -- and the failure
        # is per model per attempt: on 2026-09-03, a fresh embed job served three of five
        # models on the first try, four on the second, and all five on the third. Asking
        # for them together only says that ONE of them failed. Asking one at a time, twice,
        # both names it and usually clears it, and it happens before the sampler starts so
        # it costs a measurement nothing.
        for retriever in systems:
            for attempt in (1, 2):
                try:
                    r = requests.post(
                        f"{args.index_url}/api/v1/search",
                        json={"queries": ["Herzinfarkt"], "retrievers": [retriever],
                              "limit": 1},
                        timeout=600,
                    )
                    if r.status_code < 400:
                        break
                    if attempt == 2:
                        print(f"[sweep]   {retriever}: still failing after a retry "
                              f"({r.status_code} {r.text[:160]})", flush=True)
                except Exception as e:
                    if attempt == 2:
                        print(f"[sweep]   {retriever}: {type(e).__name__}: {e}", flush=True)

    # WHO TO POLL FOR SELF-REPORTED METRICS.
    #
    # The search-service is wherever this sweep is pointed. The embed/rerank
    # service is wherever the stack put it, which only the stack knows -- it
    # picks a free port at run time and exports it, so it is read from the
    # environment rather than guessed. Absent either, the sampler simply has one
    # fewer source: this is instrumentation, and a missing endpoint must never
    # cost a run.
    service_endpoints: dict[str, str] = {}
    if args.through_service and args.index_url:
        service_endpoints["search-service"] = (
            f"{args.index_url.rstrip('/')}/api/v1/metrics"
        )
    embed_url = os.environ.get("EMBED_SERVICE_URL") or os.environ.get("RERANK_URL")
    if embed_url:
        service_endpoints["rerank-service"] = f"{embed_url.rstrip('/')}/metrics"
    if service_endpoints:
        print(
            "[sweep] polling self-reported metrics from "
            + ", ".join(service_endpoints),
            flush=True,
        )

    sampler = (
        ServicePoller(resources, service_endpoints)
        if args.resources
        else _NullSampler()
    )
    # The machine's profile is slurm-monitor's. the cluster launcher starts
    # it around the sweep and says so (RESOURCES_MONITORED); a sweep started any
    # other way -- by hand, on a dev node, in-process -- starts it here.
    monitor = _MonitorIfNeeded(args.resources)
    with monitor, sampler, args.out.open("a", encoding="utf-8") as fh, \
            args.out.with_name(PER_QUERY).open("a", encoding="utf-8") as per_query:
        measured = 0
        for ds, split, group in groups:
            todo = [s_ for s_ in group if (ds.name, split, s_) not in done]
            for skipped in group:
                if skipped not in todo:
                    measured += 1
                    print(f"[sweep {measured}/{len(combos)}] {ds.name}/{split}/{skipped} "
                          f"— already measured", flush=True)
            if not todo:
                continue

            tag = (f"{ds.name}/{split}/{todo[0]}" if len(todo) == 1
                   else f"{ds.name}/{split}/[{len(todo)} systems]")
            timer.start(tag)
            resources.mark(tag, "phase-start")
            t0 = time.time()
            print(f"[sweep {measured + 1}-{measured + len(todo)}/{len(combos)}] {tag} ...",
                  flush=True)

            batch_rows = [{"dataset": ds.name, "split": split, "system": s_,
                           "sample_queries": args.sample_queries,
                           # The depth these numbers were measured at. Without it two runs
                           # at different limits are indistinguishable in the file, and the
                           # ANN-vs-exhaustive delta is entirely a function of this number.
                           **({"limit": args.limit} if args.through_service else {})}
                          for s_ in todo]
            try:
                if args.through_service:
                    per_system = _through_service(args, ds, split, todo)
                    # The service's own account of where this measurement's time
                    # went — embed, retrieve, rerank — taken per row rather than
                    # per run, so a slow row can be explained by the phase that
                    # made it slow rather than by a total. The gap between the
                    # summed phases and `wall_ms` is the network and the JSON.
                    phase_ms = take_timings()
                    for row in batch_rows:
                        row["service_timings"] = phase_ms
                elif todo[0] == "BM25":
                    per_system = {"BM25": evaluate_bm25(str(ds), split=split,
                                                       sample_queries=args.sample_queries)}
                else:
                    per_system = {todo[0]: evaluate_dense(
                        str(ds), todo[0], split=split,
                        batch_size=args.batch_size, device=args.device,
                        cache_dir=None if args.no_cache else args.cache_dir,
                        sample_queries=args.sample_queries,
                        encode_block_size=args.encode_block_size)}
                seconds = round(time.time() - t0, 1)
                for row in batch_rows:
                    res = per_system.get(row["system"])
                    if res is None:
                        # The batch fell back to one-at-a-time and this one still
                        # failed. Its row says so; the others keep their numbers.
                        row["error"] = "not measured: see the log for this system"
                        row["seconds"] = seconds
                        continue
                    strat = stratify_by_overlap(res.results, res.qrels, str(ds), k=10)
                    row.update(_record(res, strat))
                    per_query.write(json.dumps({
                        "dataset": ds.name, "split": split, "system": row["system"],
                        "ranks": first_relevant_ranks(res.results, res.qrels),
                    }, ensure_ascii=False) + "\n")
                    # The same bins over the overlap the deployed lexical
                    # retrievers see (lexical_overlap.py), one set per analyzer.
                    # Only present when the sidecar matched the index's core-lib;
                    # the manifest's lexical_overlap says which and why not.
                    lex = lexical_maps.get(ds.name)
                    if lex:
                        row["overlap_lexical"] = {
                            axis: _strata(stratify_by_overlap(
                                res.results, res.qrels, str(ds), k=10, overlap=m))
                            for axis, m in lex.items()
                        }
                        # The same hits in fine bins, for a figure whose x axis is
                        # the overlap itself (plots.py, plot_overlap_fine): the axis
                        # the published figures bin by, not all four.
                        if FINE_AXIS in lex:
                            row["overlap_fine"] = {
                                FINE_AXIS: stratify_fine(res.results, res.qrels, lex[FINE_AXIS], k=10)
                            }
                    # The wall time of the pass that produced this row, and how many rows
                    # came out of that same pass. Reporting the whole time as this system's
                    # cost would say a batched sweep got 23x slower per retriever; dividing
                    # it would invent a per-retriever number nothing measured. Both facts,
                    # neither invented.
                    row["seconds"] = seconds
                    row["seconds_shared_with"] = len(todo)
                    print(f"    {row['system']:24s} nDCG@10={row['ndcg@10']}  "
                          f"R@10={row['recall@10']}", flush=True)
                print(f"    -> {seconds}s for {len(todo)} system(s)", flush=True)
            except Exception as e:  # keep the sweep alive; record the failure
                err = f"{type(e).__name__}: {e}"
                for row in batch_rows:
                    row["error"] = err
                print(f"    !! FAILED: {err}\n{traceback.format_exc()}", flush=True)
            for row in batch_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            timer.end(tag)
            resources.mark(tag, "phase-end")
            rows.extend(batch_rows)
            measured += len(todo)

    if args.resources:
        resources.write(args.resources)
        print(f"[sweep] resources -> {args.resources}", flush=True)
        # The monitor this sweep started drew its figure when it stopped, before
        # series.jsonl existed; once more, with the sweep's own curves.
        monitor.replot()

    # The control's verdict, in the log whether or not a manifest is written.
    # Printed, not enforced: the rows are the measurement and are kept either
    # way; scripts/check-ann-control.py is where a failed control stops a
    # publish, and it reads the same rows.
    control = _ann_control_record(args, rows)
    if control is not None:
        print(ann_control.explain(control), flush=True)

    if args.manifest:
        _write_manifest(args, dirs, rows, timer, index_info, compatibility, systems, control,
                        lexical_records)
    print("[sweep] done", flush=True)


def _ann_control_record(args, rows) -> dict | None:
    """The ANN-vs-exact verdict for a service-backed run; None in process."""
    if not getattr(args, "through_service", False):
        return None
    expected = None
    if not args.models:
        expected = {r: list(args.ann_control_datasets) for r in args.ann_control}
    return ann_control.check(rows, tolerance=args.ann_tolerance, expected=expected)


class _MonitorIfNeeded:
    """slurm-monitor on the resources directory, unless something already runs
    one there (the cluster launcher sets RESOURCES_MONITORED) or it is not installed
    (cluster
    tooling). Inside a SLURM job it samples the job's cgroup,
    elsewhere this process and its children. Never fails the sweep."""

    def __init__(self, directory: "Path | None"):
        import shutil

        self.directory = directory
        self.started = False
        self.wanted = (
            directory is not None
            and os.environ.get("RESOURCES_MONITORED") != str(directory)
            and shutil.which("slurm-monitor") is not None
        )

    def __enter__(self) -> "_MonitorIfNeeded":
        if not self.wanted:
            if self.directory is not None and os.environ.get("RESOURCES_MONITORED") != str(self.directory):
                print("[sweep] no slurm-monitor here: the resource log will hold the services' "
                      "readings and this process only, no machine profile", flush=True)
            return self
        import subprocess

        cmd = ["slurm-monitor", "start", str(self.directory)]
        if not os.environ.get("SLURM_JOB_ID"):
            cmd += ["--subtree", str(os.getpid())]
        self.started = subprocess.run(cmd, check=False).returncode == 0
        return self

    def __exit__(self, *_exc) -> None:
        if self.started:
            import subprocess

            subprocess.run(["slurm-monitor", "stop", str(self.directory)],
                           check=False, stdout=subprocess.DEVNULL)

    def replot(self) -> None:
        if self.started:
            import subprocess

            subprocess.run(["slurm-monitor", "plot", str(self.directory)],
                           check=False, stdout=subprocess.DEVNULL)


class _NullSampler:
    """Sampling is opt-in; this keeps the `with` statement honest."""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None


def _fetch_index(url: str) -> dict | None:
    """GET /api/v1/index, or None with a reason printed.

    Deliberately not fatal on its own: the compatibility check turns a missing
    index into a recorded problem, which is the honest outcome ("could not be
    checked") rather than either a crash or a silent pass.
    """
    endpoint = url.rstrip("/") + "/api/v1/index"
    try:
        # The service resolves retriever availability here, which wakes a GPU
        # that may be asleep; a measured cold start is 25s, so the timeout has
        # room rather than the usual few seconds.
        with urllib.request.urlopen(endpoint, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
        print(f"[sweep] could not read {endpoint}: {type(e).__name__}: {e}", flush=True)
        return None


def _check_index(args, dirs) -> tuple[dict | None, dict]:
    """Compare every dataset against the deployed index, and say so out loud.

    Returns (index_info, {dataset: record}). Raises IncompatibleIndex unless
    --allow-version-mismatch, in which case the override is recorded — the
    point of recording it is that a run produced that way can never later be
    read as a matched one.
    """
    if not args.index_url:
        return None, {}

    index_info = _fetch_index(args.index_url)
    records: dict = {}
    for d in dirs:
        compat = check_dataset_against_index(
            dataset_name=d.name,
            code_system=DATASET_CODE_SYSTEMS.get(d.name),
            index_info=index_info,
            dataset_version=terminology_version_of(d),
            dataset_documents=_corpus_documents(d),
            languages=getattr(args, "languages", None) or dataset_languages(d.name),
        )
        compat = enforce(compat, allow_mismatch=args.allow_version_mismatch)
        records[d.name] = compat.record()
        state = "ok" if compat.ok else ("OVERRIDDEN" if compat.overridden else "?")
        print(f"[sweep] index compatibility {d.name}: {state}", flush=True)
        for problem in compat.problems:
            print(f"           - {problem}", flush=True)
    return index_info, records


def _check_datasets_published(args, dirs) -> None:
    """Refuse a published dataset that is not the pinned version's bytes."""
    from retrieval_benchmark.datasets import pinned_datasets_version, published_problems

    expected = (args.expect_datasets_version or os.environ.get("SLURM_DATASET_VERSION")
                or pinned_datasets_version())
    refused = []
    for d in dirs:
        problems = published_problems(d, expected)
        if problems:
            refused.append(f"{d.name}: " + "; ".join(problems))
        elif not (d / "dataset-metadata.json").exists():
            print(f"[sweep] {d.name}: not published (no dataset-metadata.json), "
                  "measured as a local build", flush=True)
    if refused:
        raise SystemExit("[sweep] refused, not the datasets this run is pinned to:\n  "
                         + "\n  ".join(refused)
                         + f"\nFetch {expected} (the dataset fetch step), or name another "
                           "version with --expect-datasets-version.")
    print(f"[sweep] datasets: published ones are {expected}", flush=True)


OVERLAP_VALUES = "overlap-values.json"
#: Beside the results: per (dataset, split, system), every query's rank of its
#: first relevant concept (runner.first_relevant_ranks). Published with the run,
#: so an analysis the aggregates did not foresee -- another binning of the
#: overlap, a subset of the queries, a paired test between two systems -- is
#: made from the pinned run instead of from queries sent again to a service
#: that has moved on since.
PER_QUERY = "per-query.jsonl"

#: The overlap the published figures bin by: padded character 3-grams,
#: IDF-weighted (Conrad's choice, 2026-09-27; plots.py).
FINE_AXIS = "bm25_3gram_wb_w"


def snapshots_sha256(terminologies: dict) -> str:
    """One digest over an index's source snapshots: sha256 of the lines
    "name\tversion\tcsv_sha256", sorted by name. The frontend's bake computes the
    same over the index it is built against, so the two can be compared."""
    import hashlib

    lines = "".join(
        f"{name}\t{(v or {}).get('version', '')}\t{(v or {}).get('csv_sha256', '')}\n"
        for name, v in sorted((terminologies or {}).items())
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _write_overlap_values(args, dirs, index_info, lexical_maps) -> Path | None:
    """Every query's overlap, per dataset, split and axis, beside --out.

    The rows carry the overlap only as four bins per (dataset, split, system);
    a density of it needs the values (plots.py, plot_overlap_density). They
    describe the dataset, not a retriever -- every query of it, the sample or
    not -- and come from the sidecars _check_lexical_overlap accepted, so a
    refused dataset has none here either.
    """
    commit = ((index_info or {}).get("core_lib") or {}).get("commit")
    datasets = {d.name: lexical_overlap.distribution(d, commit)
                for d in dirs if d.name in lexical_maps}
    if not datasets:
        return None
    path = args.out.with_name(OVERLAP_VALUES)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"core_lib": commit, "datasets": datasets}) + "\n",
                    encoding="utf-8")
    print(f"[sweep] overlap values of {len(datasets)} dataset(s) -> {path}", flush=True)
    return path


def _check_lexical_overlap(args, dirs, index_info) -> tuple[dict, dict]:
    """The analyzer overlap each dataset is stratified by, matched to the index.

    Returns ({dataset: {axis: {query id: overlap}}}, {dataset: manifest record}).
    A dataset gets the bins only when its sidecar was made with the analyzers of
    the core-lib commit the index was built with (lexical_overlap.load). A
    refusal is recorded, not fatal -- it costs the stratification, never a
    retrieval number -- unless --require-lexical-overlap.
    """
    commit = ((index_info or {}).get("core_lib") or {}).get("commit")
    maps: dict = {}
    records: dict = {}
    for d in dirs:
        try:
            by_axis, provenance = lexical_overlap.load(d, commit)
        except lexical_overlap.LexicalOverlapUnavailable as e:
            records[d.name] = {"state": "refused", "reason": str(e),
                               "index_core_lib": commit}
            print(f"[sweep] lexical overlap {d.name}: REFUSED -- {e}", flush=True)
            continue
        maps[d.name] = by_axis
        records[d.name] = lexical_overlap.manifest_record(provenance)
        print(f"[sweep] lexical overlap {d.name}: ok (core-lib "
              f"{provenance['core_lib']['commit'][:8]}, "
              + ", ".join(f"{a}={v['field']}" for a, v in provenance["axes"].items()) + ")",
              flush=True)
    refused = [n for n, r in records.items() if r["state"] != "ok"]
    if refused and getattr(args, "require_lexical_overlap", False):
        raise SystemExit(f"[sweep] --require-lexical-overlap: refused for {', '.join(refused)}")
    return maps, records


def _corpus_documents(dataset_dir) -> int | None:
    """How many documents this dataset grades, from its own stats.

    Read from stats.json rather than counted from corpus.jsonl: the check runs
    before any GPU time is spent, and re-reading six corpora to learn a number
    the builder already wrote down would be the slowest part of it.
    """
    import json

    for name in ("stats.json", "dataset-metadata.json"):
        path = dataset_dir / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for key in ("corpus", "corpus_documents"):
            if isinstance(data.get(key), int):
                return data[key]
    return None


def _write_manifest(args, dirs, rows, timer, index_info=None, compatibility=None, systems=(),
                    control=None, lexical=None) -> None:
    """The run, described well enough to be compared with another one.

    Results without this are a number nobody can attribute: two sweeps that
    disagree are either a real change or a different setup, and only the record
    says which.

    Per-dataset provenance is collected here rather than per row because a
    sweep covers a dataset several times (one row per split per system) and the
    dataset's own facts do not change between them.
    """
    from retrieval_benchmark.provenance import dataset_provenance

    manifest = run_provenance(
        execution="search-service" if getattr(args, "through_service", False) else "in-process"
    )
    manifest["benchmark"]["project_version"] = project_version()
    manifest["run"] = {
        "datasets": [d.name for d in dirs],
        # What was MEASURED, not what was asked for. Under --through-service
        # --models defaults to whatever the deployment currently serves, so the
        # request and the result are not the same list — and the manifest is a
        # record of a run, not of an intention.
        "models": list(systems),
        # What this run did NOT measure, and the deployment's own words for why.
        "not_measured": list(_UNAVAILABLE),
        "bm25": not args.no_bm25,
        "through_service": getattr(args, "through_service", False),
        "batch_size": args.batch_size,
        "device": args.device,
        "cache": None if args.no_cache else str(args.cache_dir),
        "sample_queries": args.sample_queries,
        # Recorded, not merely refused: a run someone overrode the guard for is
        # still a run, and the next person has to be able to see that it was.
        "through_ingress": bool(getattr(args, "allow_ingress", False)),
        # How the vector retrievers were chosen (select_systems), so a reader
        # of the rows knows an absent ANN id was not swept rather than failed.
        **({"vector_rows": args.vector_rows,
            "ann_control": {"retrievers": list(args.ann_control),
                            "datasets": list(args.ann_control_datasets)}}
           if getattr(args, "through_service", False) else {}),
        "encode_block_size": args.encode_block_size,
        "results_file": str(args.out),
        # Through the service, each query leaves its own designation out
        # (runner.evaluate_search_service_many, search-service leave_one_out).
        "leave_one_out": bool(getattr(args, "through_service", False))
                         and not getattr(args, "no_leave_one_out", False),
        # Except across languages, where there is no own designation to leave
        # out (datasets.CROSS_LINGUAL); and the languages each non-German
        # dataset was searched in (search-service `languages`, 0.2.8).
        "leave_one_out_never": sorted(CROSS_LINGUAL),
        "dataset_languages": dict(DATASET_LANGUAGES),
        # --languages: every dataset searched in these instead (None: its own).
        "languages_override": getattr(args, "languages", None),
        # Beside --out when _write_overlap_values had any dataset to write.
        "overlap_values_file": (str(args.out.with_name(OVERLAP_VALUES))
                                if args.out.with_name(OVERLAP_VALUES).exists() else None),
        "rows": len(rows),
        "failed_rows": sum(1 for r in rows if "error" in r),
    }
    manifest["datasets"] = {d.name: dataset_provenance(d) for d in dirs}
    if getattr(args, "through_service", False):
        # What a service-backed run was measured THROUGH. Its absence is how a
        # reader knows a run describes the pipelines in isolation rather than
        # the deployment, so recording it is the other half of that claim.
        svc = (index_info or {}).get("service")
        manifest["service"] = {
            "base_url": args.index_url,
            **({"commit": svc.get("commit")} if isinstance(svc, dict) else {}),
            # The core-lib it was built against (semsearch-core, its query-side
            # analyzers): a direct dependency of the search-service as much as
            # of the GPU job, recorded the same way as embed_service.core_lib so
            # /system can hold the run's search-service to the release's
            # core-lib like the rerank-service's.
            **({"core_lib": svc.get("core_lib")}
               if isinstance(svc, dict) and isinstance(svc.get("core_lib"), dict) else {}),
        }
    # The GPU service the queries were embedded and reranked by: its core-lib
    # (which decides the vectors), the models it served, and its reranker
    # (which decides every reranked number). The search-service's commit alone
    # said nothing about the reranker, so a reranker swap left a run looking
    # current; a consumer now compares this against the live job.
    embed_url = os.environ.get("EMBED_SERVICE_URL") or os.environ.get("RERANK_URL")
    if embed_url:
        try:
            with urllib.request.urlopen(f"{embed_url.rstrip('/')}/version", timeout=10) as r:
                version = json.loads(r.read().decode())
            models = version.get("models") or {}
            manifest["embed_service"] = {
                "base_url": embed_url,
                # Which build of rerank-service served the queries: its own
                # commit, as it reports it (rerank-service 2026-09-22+; absent
                # on an older one). The same shape as `service` above, for the
                # same reader -- the deployment's preflight, which compares it
                # with the rerank-service it pins.
                **({"commit": version["service"].get("commit")}
                   if isinstance(version.get("service"), dict) else {}),
                "core_lib": version.get("core_lib"),
                "reranker": version.get("reranker"),
                "models": sorted(models.keys()),
                # The exact uploads (name, version, project, package_id) the
                # queries were embedded with, so a deployment can check the
                # job it serves with against this run and not only by name.
                "model_identities": {
                    name: (m or {}).get("model") for name, m in models.items() if isinstance(m, dict)
                },
            }
        except Exception as e:  # noqa: BLE001 - a run without it is still a run
            manifest["embed_service"] = {"base_url": embed_url, "error": str(e)}
    manifest["timing"] = timer.record()
    if control is not None:
        # The ANN-vs-exact verdict, with the pairs and their deltas: a consumer
        # (the deployment's preflight) can refuse a run whose graph was not
        # answering what the scan answers, without re-reading the rows.
        manifest["ann_control"] = control
    if compatibility:
        manifest["compatibility"] = compatibility
    if lexical:
        # Which analyzer overlap each dataset's `overlap_lexical` bins came from:
        # the core-lib commit, the field and analyzer per axis, their
        # fingerprints, the sidecar's sha256 -- or why there are none.
        manifest["lexical_overlap"] = lexical
    if index_info:
        # Only the fields that identify the index, not its whole body. These
        # are what a consumer compares against a live deployment to decide
        # whether these numbers describe it.
        manifest["index"] = {
            k: index_info[k]
            for k in ("build_timestamp", "builder", "core_lib")
            if k in index_info
        }
        # The PACKAGE version of the index these rows were measured against.
        #
        # It was not recorded at all until 2026-09-25, and the index cannot
        # supply it: index-metadata.json describes the build (its builder, its
        # core-lib, its systems) and not the name it was published under. So it
        # comes from the environment, which is what the index fetch step was given
        # and therefore what was actually unpacked and served.
        #
        # This is now the run's IDENTITY. the publish step names the package
        # after it, so a run cannot be confused with one measured against a
        # different index, and the deployment's preflight can check a pinned run
        # against a pinned index by name alone.
        index_version = (os.environ.get("INDEX_VERSION") or "").strip()
        manifest["index"]["version"] = index_version or None
        manifest["index"]["systems"] = [
            {"system": s.get("system"), "version": s.get("version")}
            for s in (index_info.get("systems") or [])
        ]
        # What the index was built FROM: each terminology snapshot the builder
        # read, from the index's own metadata, and one digest over all of them
        # -- so a reader of the run can hold the sources of the index it
        # measured against the index a deployment serves, not only its builder.
        terms = (index_info.get("metadata") or {}).get("terminologies") or index_info.get("terminologies")
        if isinstance(terms, dict) and terms:
            manifest["index"]["terminologies"] = {
                name: {k: (v or {}).get(k) for k in ("version", "rows", "csv_sha256", "input_sha256")}
                for name, v in sorted(terms.items())
            }
            manifest["index"]["snapshots_sha256"] = snapshots_sha256(terms)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[sweep] manifest -> {args.manifest}", flush=True)


def _die_loudly() -> None:
    """Make an abrupt end say something before it ends.

    A ten-hour sweep vanished mid-row with no traceback, no message and no
    non-zero exit anyone could see: the search-service had not restarted, the
    GPU job was healthy, the host had a terabyte free, and the log simply
    stopped. "It died" is not a diagnosis, and the only reason it cost one row
    instead of the run was --resume.

    Three things, all of which the failure needed and none of which were there:

    faulthandler prints a C-level traceback for the signals that kill a process
    without raising — SIGSEGV, SIGABRT, SIGBUS — and for SIGTERM, which is what
    an OOM killer or an impatient supervisor sends. A Python traceback cannot be
    produced from those; this can.

    An excepthook so an unhandled exception is written to the log with a marker
    worth grepping for, rather than to a stderr nobody is tailing.

    An atexit line so a clean end and an abrupt one look different in the log.
    Its absence is the signal: a log whose last line is a row and not this one
    ended in a way Python never saw.
    """
    import atexit
    import faulthandler
    import signal

    # enable() already covers the fatal ones — SIGSEGV, SIGFPE, SIGABRT, SIGBUS,
    # SIGILL — and register() REFUSES them ("signal 6 cannot be registered, use
    # enable() instead"). register() is for the signals that are not fatal to
    # the interpreter but end the process anyway, which for this is SIGTERM: the
    # one an OOM killer or a supervisor sends, and the one a Python traceback
    # can never be produced from.
    faulthandler.enable(file=sys.stderr, all_threads=True)
    for name in ("SIGTERM", "SIGUSR1"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            faulthandler.register(sig, file=sys.stderr, all_threads=True, chain=True)
        except (ValueError, OSError, RuntimeError):
            # A diagnostic that refuses to start is not a reason to refuse to
            # run the sweep.
            pass

    def _hook(kind, value, tb):
        print(f"\n[sweep] DIED: {kind.__name__}: {value}", file=sys.stderr, flush=True)
        traceback.print_exception(kind, value, tb, file=sys.stderr)
        sys.stderr.flush()

    sys.excepthook = _hook
    atexit.register(lambda: print("[sweep] exiting", flush=True))


if __name__ == "__main__":
    _die_loudly()
    main()
