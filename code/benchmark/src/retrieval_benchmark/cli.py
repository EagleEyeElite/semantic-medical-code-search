"""Command-line entry point: build BEIR datasets and evaluate models.

    # Build a ClaML terminology (in-process tfc), both query splits:
    retrieval-benchmark build claml --terminology icd10gm \
        --claml   data/icd10gm2026syst-claml/Klassifikationsdateien/icd10gm2026syst_claml_*.xml \
        --alphaid data/alphaidse2026/icd10gm2026_alphaidse_edvtxt_*.txt \
        --out datasets/icd10gm-de

    # Build the Orphanet rare-disease dataset (in-process tfc), both query splits:
    retrieval-benchmark build orpha \
        --nomenclature data/orphanet/ORPHAnomenclature_de.xml \
        --alphaid      data/alphaidse2026/icd10gm2026_alphaidse_edvtxt_*.txt \
        --out datasets/orpha-de

    # Build SNOMED CT from the live termzilla server (whole German edition,
    # untranslated concepts dropped; `synonym` split only). Same thing in Python:
    # `retrieval_benchmark.sources.snomed.build("datasets/snomed-de")`
    retrieval-benchmark build snomed --out datasets/snomed-de

    # Build LOINC (German linguistic variant, release-pinned) from termzilla.
    # Same thing in Python: `retrieval_benchmark.sources.loinc.build("datasets/loinc-de")`
    retrieval-benchmark build loinc --out datasets/loinc-de

    # English, and across languages (2026-10-25):
    retrieval-benchmark build snomed --language en-US --out datasets/snomed-en
    retrieval-benchmark build snomed-cross --queries de-DE --corpus en-US --out datasets/snomed-de2en
    retrieval-benchmark build snomed-cross --queries en-US --corpus de-DE --out datasets/snomed-en2de
    retrieval-benchmark build loinc --language en-US --out datasets/loinc-en
    retrieval-benchmark build loinc-cross --queries de-DE --corpus en-US --out datasets/loinc-de2en
    retrieval-benchmark build loinc-cross --queries en-US --corpus de-DE --out datasets/loinc-en2de
    retrieval-benchmark build orpha --nomenclature data/orphanet/ORPHAnomenclature_en_2025.xml \
        --out datasets/orpha-en
    retrieval-benchmark build orpha-cross --queries-nomenclature data/orphanet/ORPHAnomenclature_de.xml \
        --corpus-nomenclature data/orphanet/ORPHAnomenclature_en_2025.xml \
        --alphaid data/alphaidse2026/icd10gm2026_alphaidse_edvtxt_*.txt --out datasets/orpha-de2en
    retrieval-benchmark build orpha-cross --queries-nomenclature data/orphanet/ORPHAnomenclature_en_2025.xml \
        --corpus-nomenclature data/orphanet/ORPHAnomenclature_de.xml --out datasets/orpha-en2de

    # Evaluate a model (or the BM25 baseline) on a built dataset, per split.
    # `test` aliases the primary split (`lookup`); `synonym` is the secondary one.
    retrieval-benchmark eval --dataset datasets/icd10gm-de --split lookup \
        --model FremyCompany/BioLORD-2023-M
    retrieval-benchmark eval --dataset datasets/icd10gm-de --split synonym --bm25

    # Per-query lexical overlap as the deployed lexical retrievers see it
    # (bm25_word and bm25_3gram_wb analyzers, core-lib at the INDEX's commit). Writes
    # datasets/<name>/lexical-overlap/<commit>.{jsonl,json}; a sweep uses it only
    # when the commit matches the index it measures:
    retrieval-benchmark lexical-overlap --core-lib 20317fd2 \
        --dataset datasets/icd10gm-de --dataset datasets/ops-de

Heavy dependencies (torch / beir / a JVM) load only inside the handler that needs
them, so `--help` and unrelated subcommands stay fast.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


# --------------------------------------------------------------------------- build

def _build_claml(args) -> None:
    from .beir import build_dataset, format_stats
    from .datasets import record_terminology_version
    from .sources import claml
    from .sources.alphaid import parse_alphaid

    kw = {"jar": args.jar} if args.jar else {}
    concepts = claml.load(args.terminology, args.claml, **kw)
    # Read from the file being built from, not from an argument: this is what
    # the compatibility check later compares against the deployed index, and a
    # version restated by hand at publish time is a version that can be wrong.
    version = claml.terminology_version(args.claml)
    pairs = parse_alphaid(args.alphaid, args.alphaid_format) if args.alphaid else None
    stats = build_dataset(
        concepts, args.out,
        corpus_kinds=claml.corpus_kinds(args.terminology),
        index_pairs=pairs,
        ancestor_fallback=bool(args.alphaid),  # ICD/OPS hierarchical codes
        keep_trivial=args.keep_trivial,
        context=args.context,
    )
    record_terminology_version(args.out, version)
    print(format_stats(stats, args.out))


def _build_orpha(args) -> None:
    from .beir import build_dataset, format_stats
    from .sources import orphanet
    from .sources.alphaid import parse_alphaid

    kw = {"jar": args.jar} if args.jar else {}
    concepts = orphanet.load(args.nomenclature, keep_inactive=args.keep_inactive, **kw)
    pairs = parse_alphaid(args.alphaid, target="orpha") if args.alphaid else None
    stats = build_dataset(
        concepts, args.out,
        corpus_kinds=None,          # every DisorderType stays; the index codes to them
        index_pairs=pairs,
        ancestor_fallback=False,    # ORPHAcodes are flat, there is no ancestor to fall back to
        keep_trivial=args.keep_trivial,
    )
    print(format_stats(stats, args.out))


def _build_orpha_cross(args) -> None:
    from .beir import build_dataset, format_stats
    from .sources import orphanet
    from .sources.alphaid import parse_alphaid

    kw = {"jar": args.jar} if args.jar else {}
    concepts = orphanet.cross_lingual_concepts(
        args.queries_nomenclature, args.corpus_nomenclature, **kw)
    pairs = parse_alphaid(args.alphaid, target="orpha") if args.alphaid else None
    stats = build_dataset(
        concepts, args.out,
        corpus_kinds=None,
        index_pairs=pairs,
        ancestor_fallback=False,
        keep_trivial=args.keep_trivial,
    )
    print(format_stats(stats, args.out))


def _build_snomed(args) -> None:
    from .beir import format_stats
    from .sources import snomed

    stats = snomed.build(
        args.out,
        root=args.isa,
        language=args.language,
        base_url=args.base or snomed.DEFAULT_BASE_URL,
        keep_untranslated=args.keep_untranslated,
        keep_trivial=args.keep_trivial,
    )
    print(format_stats(stats, args.out))


def _build_snomed_cross(args) -> None:
    from .beir import format_stats
    from .sources import snomed

    stats = snomed.build_cross_lingual(
        args.out,
        queries=args.queries,
        corpus=args.corpus,
        root=args.isa,
        base_url=args.base or snomed.DEFAULT_BASE_URL,
        keep_trivial=args.keep_trivial,
    )
    print(format_stats(stats, args.out))


def _build_loinc(args) -> None:
    from .beir import format_stats
    from .sources import loinc

    stats = loinc.build(
        args.out,
        version=args.version,
        valueset_url=args.valueset,
        language=args.language,
        base_url=args.base or loinc.DEFAULT_BASE_URL,
        keep_untranslated=args.keep_untranslated,
        keep_inactive=args.keep_inactive,
        keep_trivial=args.keep_trivial,
    )
    print(format_stats(stats, args.out))


# ---------------------------------------------------------------------------- eval

def _build_loinc_cross(args) -> None:
    from .beir import format_stats
    from .sources import loinc

    stats = loinc.build_cross_lingual(
        args.out,
        queries=args.queries,
        corpus=args.corpus,
        version=args.version,
        base_url=args.base or loinc.DEFAULT_BASE_URL,
        keep_trivial=args.keep_trivial,
    )
    print(format_stats(stats, args.out))


def _parse_devices(spec: str | None) -> list[str] | None:
    """'all' -> every visible CUDA device; otherwise a comma-separated list."""
    if not spec:
        return None
    if spec == "all":
        import torch

        count = torch.cuda.device_count()
        if count < 2:
            return None
        return [f"cuda:{i}" for i in range(count)]
    return [d.strip() for d in spec.split(",") if d.strip()]


def _eval(args) -> None:
    from .eval import (
        evaluate_bm25,
        evaluate_dense,
        evaluate_search_service,
        format_report,
        pipeline_label as _pipeline_label,
        stratify_by_overlap,
    )

    dataset = os.path.basename(os.path.normpath(args.dataset))
    if args.service:
        pipeline = args.service_retriever
        if args.service_rerank:
            rerank = {"id": args.service_rerank}
            if args.service_candidates:
                rerank["candidates"] = args.service_candidates
            pipeline = {"retrieve": args.service_retriever, "rerank": rerank}
        result = evaluate_search_service(
            args.dataset, split=args.split,
            base_url=args.service, pipeline=pipeline,
        )
        # Label the run with the pipeline the service itself reports back, so a results row
        # names exactly what ran rather than what was asked for.
        model = "service:" + _pipeline_label(pipeline)
    elif args.bm25:
        result = evaluate_bm25(args.dataset, split=args.split)
        model = "BM25"
    else:
        result = evaluate_dense(
            args.dataset, args.model, split=args.split,
            batch_size=args.batch_size, device=args.device,
            devices=_parse_devices(args.devices),
            cache_dir=args.cache_dir,
        )
        model = args.model
    strat = stratify_by_overlap(result.results, result.qrels, args.dataset, k=10)
    print(format_report(
        result, model=model, dataset=dataset, split=args.split,
        n_docs=result.n_docs, n_queries=result.n_queries, strat=strat,
    ))


def _lexical_overlap(args) -> None:
    import json
    import urllib.request

    from . import lexical_overlap as lo

    commit = args.core_lib
    if args.index_url:
        with urllib.request.urlopen(f"{args.index_url.rstrip('/')}/api/v1/index",
                                    timeout=60) as resp:
            commit = (json.load(resp).get("core_lib") or {}).get("commit")
        if not commit:
            raise SystemExit(f"{args.index_url} does not state its core-lib commit")
    if args.index_dir:
        meta = Path(args.index_dir) / "index-metadata.json"
        commit = (json.loads(meta.read_text(encoding="utf-8")).get("core_lib") or {}).get("commit")
        if not commit:
            raise SystemExit(f"{meta} does not state its core-lib commit")
    datasets = [Path(d) for d in args.dataset]
    if args.missing:
        # The sweep's own guard decides what is missing: a sidecar it would accept
        # is kept, anything it would refuse is made again.
        todo = []
        for d in datasets:
            try:
                lo.load(d, commit)
                print(f"{d.name}: analyzer overlap for core-lib {commit[:8]} present")
            except lo.LexicalOverlapUnavailable:
                todo.append(d)
        datasets = todo
        if not datasets:
            return
    tc = lo.toolchain(commit)
    print(f"core-lib {tc.core_lib_commit[:8]} ({tc.core_lib_version}), Lucene "
          f"{tc.describe.get('lucene_version')}, AnalyzeCli from {tc.analyze_cli_commit[:8]}")
    for field, fingerprint in tc.describe.get("fields", {}).items():
        print(f"  {field:15s} fingerprint {fingerprint[:16]}")
    for dataset in datasets:
        prov = lo.annotate(dataset, tc)
        print(f"{prov['dataset']['name']}: {prov['queries']} queries -> "
              f"{lo.SIDECAR_DIR}/{prov['file']['name']}")
        for axis, per_split in prov["hist"].items():
            for split, hist in per_split.items():
                print(f"  {axis:12s} {split:8s} " + "  ".join(
                    f"{b}={n}" for b, n in hist.items()))


# ----------------------------------------------------------------------- argparse

def build_parser() -> argparse.ArgumentParser:
    from .sources.claml import TERMINOLOGIES

    p = argparse.ArgumentParser(prog="retrieval-benchmark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="Build a BEIR dataset from a terminology.")
    bsub = build.add_subparsers(dest="source", required=True)

    bc = bsub.add_parser("claml", help="ClaML terminology via the in-process tfc bridge.")
    bc.add_argument("--terminology", required=True, choices=TERMINOLOGIES)
    bc.add_argument("--claml", required=True, type=Path, help="ClaML XML file.")
    bc.add_argument("--alphaid", type=Path,
                    help="Alpha-ID/alphabet file or dir -> the `index` split. Optional.")
    bc.add_argument("--alphaid-format", default="auto",
                    choices=("auto", "se", "classic", "who", "ops"))
    bc.add_argument("--jar", type=Path, default=None, help="Override the tfc jar path.")
    bc.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries that merely restate their target's preferred label "
                         "(dropped by default: free hits for the lexical baseline).")
    bc.add_argument("--context", type=int, default=0, metavar="N",
                    help="Write the N nearest ancestor labels into each corpus doc's `text`. "
                         "Use for terminologies with fragment leaf labels (OPS, ICF).")
    bc.add_argument("--out", required=True, type=Path)
    bc.set_defaults(func=_build_claml)

    bo = bsub.add_parser("orpha", help="Orphanet ORPHAcodes via the in-process tfc bridge.")
    bo.add_argument("--nomenclature", required=True, type=Path,
                    help="ORPHAnomenclature_de.xml (German Orphanet nomenclature pack), or "
                         "the English pack's ORPHAnomenclature_en_<year>.xml.")
    bo.add_argument("--alphaid", type=Path,
                    help="Alpha-ID-SE file -> the `index` split, read from its "
                         "Orpha-Kennnummer column. Optional.")
    bo.add_argument("--jar", type=Path, default=None, help="Override the tfc jar path.")
    bo.add_argument("--keep-inactive", action="store_true",
                    help="Keep retired ORPHAcodes (veraltet / abgelehnt / nicht selten "
                         "in Europa). Dropped by default; no index phrase points at one.")
    bo.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries that merely restate their target's preferred label.")
    bo.add_argument("--out", required=True, type=Path)
    bo.set_defaults(func=_build_orpha)

    bq = bsub.add_parser(
        "orpha-cross",
        help="ORPHAcodes across languages: one pack's names and synonyms as queries, the "
             "other's names as the corpus (orpha-de2en, orpha-en2de).")
    bq.add_argument("--queries-nomenclature", required=True, type=Path)
    bq.add_argument("--corpus-nomenclature", required=True, type=Path)
    bq.add_argument("--alphaid", type=Path,
                    help="Alpha-ID-SE file -> a `lookup` split of German phrases; only "
                         "for an English corpus (orpha-de2en).")
    bq.add_argument("--jar", type=Path, default=None, help="Override the tfc jar path.")
    bq.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries identical to their target's name.")
    bq.add_argument("--out", required=True, type=Path)
    bq.set_defaults(func=_build_orpha_cross)

    from .sources.termzilla import SNOMED_ROOT

    bs = bsub.add_parser("snomed", help="SNOMED CT via termzilla $expand (whole tree by default).")
    bs.add_argument("--isa", default=SNOMED_ROOT, metavar="SCTID",
                    help=f"SNOMED concept id; expands descendants-or-self. "
                         f"Default {SNOMED_ROOT} = the SNOMED root, i.e. the whole edition.")
    bs.add_argument("--language", default="de-DE")
    bs.add_argument("--keep-untranslated", action="store_true",
                    help="Keep concepts with no term in --language. Off by default: 261,201 of "
                         "the German edition's 379,991 concepts have none, and keeping them puts "
                         "English labels in a German corpus.")
    bs.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries that merely restate their target's preferred label.")
    bs.add_argument("--base", default=None, help="termzilla FHIR base URL (default: prod).")
    bs.add_argument("--out", required=True, type=Path)
    bs.set_defaults(func=_build_snomed)

    bx = bsub.add_parser(
        "snomed-cross",
        help="SNOMED CT across languages: one language's terms as queries, the other's "
             "displays as the corpus (snomed-de2en, snomed-en2de).")
    bx.add_argument("--queries", required=True, metavar="LANG", help="e.g. de-DE")
    bx.add_argument("--corpus", required=True, metavar="LANG", help="e.g. en-US")
    bx.add_argument("--isa", default=SNOMED_ROOT, metavar="SCTID")
    bx.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries identical to their target's display.")
    bx.add_argument("--base", default=None, help="termzilla FHIR base URL (default: prod).")
    bx.add_argument("--out", required=True, type=Path)
    bx.set_defaults(func=_build_snomed_cross)

    from .sources.loinc import LOINC_ALL_CODES_VS
    from .sources.loinc import VERSION as LOINC_VERSION

    bl = bsub.add_parser("loinc", help="LOINC (German variant) via termzilla $expand.")
    bl.add_argument("--valueset", default=LOINC_ALL_CODES_VS,
                    help=f"LOINC ValueSet canonical url to expand. Default "
                         f"{LOINC_ALL_CODES_VS} = the implicit all-codes value set; the "
                         f"German slice is cut by --language, not by a German value set "
                         f"(there is none).")
    bl.add_argument("--version", default=LOINC_VERSION, metavar="RELEASE",
                    help=f"LOINC release to pin (valueSetVersion). Default {LOINC_VERSION}, "
                         f"the release the deployed index was built from. Pass an empty "
                         f"string to let the server choose -- which then moves the corpus "
                         f"between runs.")
    bl.add_argument("--language", default="de-DE")
    bl.add_argument("--keep-untranslated", action="store_true",
                    help="Keep concepts with no term in --language. Off by default: 90,613 "
                         "of release 2.82's 109,325 codes have none, and LOINC has no plain "
                         "synonym to fall back to, so they would enter under their English "
                         "ShortName ('R wave dur L-AVR').")
    bl.add_argument("--keep-inactive", action="store_true",
                    help="Keep deprecated LOINC codes (702 of the 18,712 German-labelled "
                         "ones on 2.82). Dropped by default, as in the deployed index.")
    bl.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries that merely restate their target's preferred label.")
    bl.add_argument("--base", default=None, help="termzilla FHIR base URL (default: prod).")
    bl.add_argument("--out", required=True, type=Path)
    bl.set_defaults(func=_build_loinc)

    by = bsub.add_parser(
        "loinc-cross",
        help="LOINC across languages: one language's long common name and FSN as "
             "queries, the other's long common names as the corpus (loinc-de2en, "
             "loinc-en2de).")
    by.add_argument("--queries", required=True, metavar="LANG", help="e.g. de-DE")
    by.add_argument("--corpus", required=True, metavar="LANG", help="e.g. en-US")
    by.add_argument("--version", default=LOINC_VERSION, metavar="RELEASE")
    by.add_argument("--keep-trivial", action="store_true",
                    help="Keep queries identical to their target's name.")
    by.add_argument("--base", default=None, help="termzilla FHIR base URL (default: prod).")
    by.add_argument("--out", required=True, type=Path)
    by.set_defaults(func=_build_loinc_cross)

    ev = sub.add_parser("eval", help="Evaluate a model (or BM25) on a built dataset.")
    ev.add_argument("--dataset", required=True, help="Path to a BEIR-format dataset folder.")
    ev.add_argument("--split", default="test",
                    help="qrels split: lookup (primary, = test) or synonym (secondary).")
    ev.add_argument("--model", default="intfloat/multilingual-e5-small",
                    help="SentenceTransformer model id (ignored with --bm25).")
    ev.add_argument("--bm25", action="store_true", help="Run the BM25 lexical baseline instead.")
    ev.add_argument("--service", default=None, metavar="BASE_URL",
                    help="Evaluate THROUGH the deployed search-service at this base URL "
                         "(e.g. http://localhost:8080) instead of in-process.")
    ev.add_argument("--service-retriever", default="sapbert", metavar="ID",
                    help="Which retriever to measure (with --service). Ids are published by "
                         "GET /api/v1/retrievers and depend on the loaded index — typically "
                         "biolord, biolord_exact, biolord_bare, bm25_word, bm25_3gram_wb. "
                         "sapbert vs sapbert_exact on the same dataset = the ANN recall loss.")
    ev.add_argument("--service-rerank", default=None, metavar="ID",
                    help="Optional reranker to apply on top of --service-retriever, e.g. "
                         "qwen3_reranker. Omit to measure retrieval alone.")
    ev.add_argument("--service-candidates", type=int, default=None, metavar="N",
                    help="Candidate pool the reranker reorders (requires --service-rerank). "
                         "Reranking cannot improve on a pool the size of the result set.")
    ev.add_argument("--batch-size", type=int, default=64)
    ev.add_argument(
        "--cache-dir",
        default=None,
        help="Cache encoded documents and queries here, keyed by model, prefix, "
             "device count and the texts themselves. Re-running the same "
             "evaluation then skips the encoding, which is nearly all of its "
             "wall time. Off by default: a cached vector cannot notice a change "
             "to the encoding code (see _CACHE_VERSION in eval/model.py)."
    )
    ev.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto).")
    ev.add_argument("--devices", default=None, metavar="SPEC",
                    help="Encode across several GPUs: 'all' for every visible CUDA device, "
                         "or a comma-separated list like 'cuda:0,cuda:1'. A dense evaluation "
                         "is mostly corpus encoding and otherwise uses one GPU while the rest "
                         "of the node idles. NOT bit-identical to single-GPU: length-sorting "
                         "happens per worker chunk, which moved MRR@10 by 4e-4 in testing "
                         "while NDCG and Recall were unchanged.")
    ev.set_defaults(func=_eval)

    lx = sub.add_parser(
        "lexical-overlap",
        help="Per-query overlap through the bm25_word / bm25_3gram_wb analyzers (core-lib).")
    which = lx.add_mutually_exclusive_group(required=True)
    which.add_argument("--core-lib", metavar="COMMIT",
                       help="core-lib commit whose analyzers to use -- the index's "
                            "(index-metadata core_lib.commit).")
    which.add_argument("--index-url", metavar="BASE_URL",
                       help="Read the core-lib commit from this search-service's "
                            "GET /api/v1/index instead.")
    which.add_argument("--index-dir", metavar="DIR",
                       help="Read the core-lib commit from this index's "
                            "index-metadata.json instead (what CI measures).")
    lx.add_argument("--dataset", action="append", required=True,
                    help="Dataset folder; repeat for several.")
    lx.add_argument("--missing", action="store_true",
                    help="Only the datasets whose sidecar the sweep would refuse "
                         "(none, another core-lib, a rebuilt dataset, edited).")
    lx.set_defaults(func=_lexical_overlap)

    return p


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
