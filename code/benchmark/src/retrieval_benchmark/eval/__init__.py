"""BEIR evaluation harness: dense retrieval, BM25 baseline, reporting.

Successor to the single-file ``benchmark.py`` of the predecessor benchmark, split into
a model wrapper (:mod:`.model`) and reusable runners (:mod:`.runner`). Import
is cheap: torch / sentence-transformers / beir load only when an evaluator or
model is actually used.
"""

from .model import E5_DOC_PREFIX, E5_QUERY_PREFIX, PrefixedSentenceBERT
from .runner import (
    DATASET_CODE_SYSTEMS,
    EvalResult,
    evaluate_bm25,
    evaluate_dense,
    evaluate_search_service,
    evaluate_search_service_many,
    format_report,
    pipeline_label,
    stratify_by_overlap,
)

__all__ = [
    "DATASET_CODE_SYSTEMS",
    "E5_DOC_PREFIX",
    "E5_QUERY_PREFIX",
    "EvalResult",
    "PrefixedSentenceBERT",
    "evaluate_bm25",
    "evaluate_dense",
    "evaluate_search_service",
    "evaluate_search_service_many",
    "format_report",
    "pipeline_label",
    "stratify_by_overlap",
]
